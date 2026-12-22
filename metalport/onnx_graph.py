"""Small, explicit ONNX opset 17/18 inference path for trusted FP32 graphs.

Only shape arithmetic and bounded index metadata use the host. All floating-point
activations and learned weights stay on MPS. TensorRT plans are not ONNX.
"""

from collections import Counter
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .graph_ops import require
from .runtime import Unsupported, record

# Reject unknown options instead of silently applying different semantics.
_ATTRIBUTES = {
    "Constant": {"value"},
    "Conv": {"kernel_shape", "strides", "pads", "dilations", "group"},
    "MaxPool": {"kernel_shape", "strides", "pads", "dilations", "ceil_mode"},
    "AveragePool": {
        "kernel_shape",
        "strides",
        "pads",
        "ceil_mode",
        "count_include_pad",
    },
    "BatchNormalization": {"epsilon", "momentum", "training_mode"},
    "Neg": set(),
    "GlobalAveragePool": set(),
    "Relu": set(),
    "Sigmoid": set(),
    "HardSwish": set(),
    "HardSigmoid": {"alpha", "beta"},
    "Clip": set(),
    "Add": set(),
    "Mul": set(),
    "Div": set(),
    "Flatten": {"axis"},
    "Gemm": {"transA", "transB", "alpha", "beta"},
    "MatMul": set(),
    "Concat": {"axis"},
    "Shape": set(),
    "Gather": {"axis"},
    "GatherElements": {"axis"},
    "CumSum": {"exclusive", "reverse"},
    "Tanh": set(),
    "Cast": {"to"},
    "Unsqueeze": set(),
    "Reshape": {"allowzero"},
    "Transpose": {"perm"},
    "Slice": set(),
    "ReduceMean": {"axes", "keepdims"},
    "Identity": set(),
    "LayerNormalization": {"axis", "epsilon", "stash_type"},
    "Softmax": {"axis"},
    "Erf": set(),
    "ConstantOfShape": {"value"},
    "Expand": set(),
    "Equal": set(),
    "GreaterOrEqual": set(),
    "Where": set(),
    "Not": set(),
    "Sub": set(),
    "Mod": {"fmod"},
    "Range": set(),
    "Pad": {"mode"},
    "ScatterND": {"reduction"},
    "Resize": {
        "coordinate_transformation_mode",
        "cubic_coeff_a",
        "mode",
        "nearest_mode",
        "antialias",
        "axes",
        "exclude_outside",
    },
    "Pow": set(),
}


def _meta(x):
    require(
        x.is_cpu and x.dtype == torch.int64 and x.numel() <= 64,
        "Expected bounded integer ONNX shape metadata",
    )
    return x


def _vector(x):
    require(x.ndim == 1, "Expected a shape vector")
    return _meta(x).tolist()


def _indices(x):
    require(
        x.is_cpu
        and x.dtype in (torch.int64, torch.int32, torch.bool)
        and x.numel() <= 65536,
        "Expected bounded ONNX index metadata",
    )
    return x


def _scatter(x, index, updates):
    """Scatter a small, statically checked coordinate grid onto an MPS tensor."""
    _indices(index)
    require(index.dtype == torch.int64 and index.ndim >= 1)
    width = index.size(-1)
    require(0 < width <= x.ndim and updates.shape == index.shape[:-1] + x.shape[width:])
    dims = torch.tensor(x.shape[:width], device="cpu", dtype=torch.int64)
    require(
        bool(((index >= -dims) & (index < dims)).all()), "Scatter index out of bounds"
    )
    index = index.remainder(dims).reshape(-1, width)
    require(
        index.unique(dim=0).shape[0] == index.shape[0], "Repeated ScatterND coordinate"
    )
    out = x.clone()
    out[tuple(index.to(x.device).unbind(1))] = updates.reshape(
        index.size(0), *x.shape[width:]
    )
    return out


def _run(op, a, args):
    x = args[0]
    if op == "Identity":
        return x
    if op == "Neg":
        if x.is_cpu:
            require(_indices(x).dtype in (torch.int32, torch.int64))
        return -x
    if op == "BatchNormalization":
        epsilon = a.get("epsilon", 1e-5)
        require(
            len(args) == 5
            and x.ndim in (2, 3, 4, 5)
            and a.get("training_mode", 0) == 0
            and math.isfinite(epsilon)
            and epsilon >= 0
            and all(t.is_mps and t.dtype == torch.float32 for t in args)
            and all(t.shape == (x.shape[1],) for t in args[1:]),
            "Expected inference BatchNormalization with channel statistics",
        )
        _, scale, bias, mean, variance = args
        return F.batch_norm(x, mean, variance, scale, bias, training=False, eps=epsilon)
    if op == "Shape":
        return torch.tensor(x.shape, dtype=torch.int64, device="cpu")
    if op == "CumSum":
        # Position counters from a padding mask. Keep the ONNX accumulator
        # width, including int32 wraparound, and reject other scan orders.
        axis = _indices(args[1])
        require(
            _indices(x).dtype in (torch.int32, torch.int64)
            and not a.get("exclusive")
            and not a.get("reverse")
            and axis.dtype in (torch.int32, torch.int64)
            and axis.ndim == 0
            and -x.ndim <= axis.item() < x.ndim,
            "Expected bounded inclusive position scan",
        )
        return x.cumsum(axis.item(), dtype=x.dtype)
    if op == "GatherElements":
        ids = _indices(args[1])
        axis = a.get("axis", 0)
        require(
            ids.dtype == torch.int64 and -x.ndim <= axis < x.ndim and ids.ndim == x.ndim
        )
        axis %= x.ndim
        require(all(n <= x.size(i) for i, n in enumerate(ids.shape) if i != axis))
        length = x.size(axis)
        require(
            length > 0 and bool(((ids >= -length) & (ids < length)).all()),
            "ONNX GatherElements index out of bounds",
        )
        if not x.is_mps:
            _indices(x)
        return x.gather(axis, ids.remainder(length).to(x.device))
    if op in ("Add", "Mul", "Div", "Sub", "Mod"):
        y = args[1]
        require(x.device == y.device and x.dtype == y.dtype)
        if x.is_cpu:
            require(
                x.dtype in (torch.int32, torch.int64)
                and torch.broadcast_shapes(x.shape, y.shape).numel() <= 65536
            )
            _indices(x)
            _indices(y)
        else:
            require(x.dtype == torch.float32)
        if op == "Div":
            return x / y if x.is_mps else torch.div(x, y, rounding_mode="trunc")
        if op == "Sub":
            return x - y
        if op == "Mod":
            require(x.is_cpu and not a.get("fmod") and bool((y > 0).all()))
            return x % y
        return x + y if op == "Add" else x * y
    if op == "Range":
        require(all(t.ndim == 0 for t in args))
        start, end, step = (_meta(t).item() for t in args)
        require(step != 0 and len(range(start, end, step)) <= 65536)
        return torch.tensor(
            list(range(start, end, step)), device="cpu", dtype=torch.int64
        )
    if op == "ConstantOfShape":
        dims = _vector(x)
        value, dtype = a["value"]
        require(
            all(n >= 0 for n in dims)
            and math.prod(dims) <= (65536 if dtype == torch.int64 else 2**26)
        )
        return torch.full(
            dims, value, dtype=dtype, device="cpu" if dtype == torch.int64 else "mps"
        )
    if op in ("Equal", "GreaterOrEqual"):
        y = args[1]
        require(y.device == x.device and y.dtype == x.dtype)
        if x.is_cpu:
            _indices(x)
            _indices(y)
            require(torch.broadcast_shapes(x.shape, y.shape).numel() <= 65536)
        if op == "GreaterOrEqual":
            require(x.dtype in (torch.int64, torch.float32))
            return x >= y
        return x == y
    if op == "Not":
        require(x.dtype == torch.bool)
        return ~x
    if op == "Where":
        require(
            x.dtype == torch.bool
            and args[1].dtype == args[2].dtype
            and x.device == args[1].device == args[2].device
        )
        return torch.where(*args)
    if op == "Expand":
        dims = _vector(args[1])
        require(all(n >= 0 for n in dims))
        return x.expand(torch.broadcast_shapes(tuple(x.shape), dims))
    if op == "Concat":
        require(all(t.device == x.device and t.dtype == x.dtype for t in args))
        return torch.cat(args, dim=a["axis"])
    if op == "Cast":
        if a["to"] == 1:
            # Swin builds a regional attention mask from integer pixel
            # coordinates. Keep the floating mask and all activations on MPS.
            if x.is_cpu:
                return _indices(x).to(device="mps", dtype=torch.float32)
            return x.float()
        if a["to"] == 9 and x.is_mps:
            return x.bool()
        if a["to"] == 6:
            return _indices(x).int()
        require(a["to"] == 7, "Unsupported ONNX index cast")
        return _indices(x).long()
    if op == "Gather":
        if x.is_mps:
            ids = _indices(args[1])
            axis = a.get("axis", 0)
            require(ids.dtype == torch.int64 and -x.ndim <= axis < x.ndim)
            axis %= x.ndim
            length = x.size(axis)
            require(
                length > 0 and bool(((ids >= -length) & (ids < length)).all()),
                "ONNX Gather index out of bounds",
            )
            if not ids.ndim:
                return x.select(axis, ids.item())
            shape = (*x.shape[:axis], *ids.shape, *x.shape[axis + 1 :])
            require(math.prod(shape) <= 2**26, "ONNX Gather result exceeds limit")
            normalized = ids.flatten().remainder(length).to("mps")
            return x.index_select(axis, normalized).reshape(shape)
        require(a.get("axis", 0) == 0 and x.ndim == 1)
        return _meta(x)[_meta(args[1])]
    if op == "Unsqueeze":
        axes = _vector(args[1])
        rank = x.ndim + len(axes)
        require(all(-rank <= axis < rank for axis in axes))
        axes = sorted(axis % rank for axis in axes)
        require(len(set(axes)) == len(axes))
        for axis in axes:
            x = x.unsqueeze(axis)
        return x
    if op == "Reshape":
        dims = _vector(args[1])
        if not a.get("allowzero"):
            dims = [v if v else x.size(i) for i, v in enumerate(dims)]
        return x.reshape(dims)
    if op == "Transpose":
        return x.permute(a.get("perm", list(reversed(range(x.ndim)))))
    if op == "Slice":
        starts, ends, *rest = [_vector(t) for t in args[1:]]
        axes = rest[0] if rest else list(range(len(starts)))
        steps = rest[1] if len(rest) > 1 else [1] * len(starts)
        seen = set()
        for left, right, axis, step in zip(starts, ends, axes, steps, strict=True):
            require(
                step != 0 and -x.ndim <= axis < x.ndim and axis % x.ndim not in seen
            )
            seen.add(axis % x.ndim)
            if step < 0:
                idx = range(*slice(left, right, step).indices(_indices(x).size(axis)))
                x = x.index_select(
                    axis, torch.tensor(list(idx), dtype=torch.long, device="cpu")
                )
            else:
                x = torch.ops.aten.slice.Tensor(x, axis, left, right, step)
        return x
    require(x.is_mps and x.dtype == torch.float32, "Expected an MPS activation")
    if op == "LayerNormalization":
        axis = a.get("axis", -1)
        require(-x.ndim <= axis < x.ndim and a.get("stash_type", 1) == 1)
        return F.layer_norm(
            x,
            tuple(x.shape[axis:]),
            args[1],
            args[2] if len(args) == 3 else None,
            a.get("epsilon", 1e-5),
        )
    if op == "Softmax":
        return x.softmax(a.get("axis", -1))
    if op == "Erf":
        return x.erf()
    if op == "Resize":
        require(
            len(args) == 4
            and args[1:3] == (None, None)
            and x.ndim == 4
            and a.get("mode") in (b"linear", b"cubic")
            and a.get("coordinate_transformation_mode", b"half_pixel") == b"half_pixel"
        )
        sizes = _vector(args[3])
        if "axes" in a:
            require(a["axes"] == [2, 3])
        else:
            require(len(sizes) == 4 and tuple(sizes[:2]) == x.shape[:2])
            sizes = sizes[2:]
        aa = a.get("antialias", 0)
        if a["mode"] == b"linear":
            require(
                len(sizes) == 2
                and min(sizes) > 0
                and aa == 0
                and not a.get("exclude_outside")
            )
            return F.interpolate(x, size=sizes, mode="bilinear", align_corners=False)
        require(
            len(sizes) == 2
            and min(sizes) > 0
            and aa in (0, 1)
            and a.get("exclude_outside", 0) == aa
            and a.get("cubic_coeff_a", -0.75) == (-0.5 if aa else -0.75)
        )
        return F.interpolate(
            x, size=sizes, mode="bicubic", align_corners=False, antialias=bool(aa)
        )
    if op == "Pad":
        require(
            a.get("mode", b"constant") == b"constant"
            and (len(args) == 2 or args[2] is None)
        )
        pad = _vector(args[1])
        require(len(pad) == 2 * x.ndim and min(pad) >= 0)
        pairs = [(pad[j], pad[j + x.ndim]) for j in range(x.ndim)]
        # Only pass the axes that need padding. A channels-last video
        # may have a nonzero time pad four axes from the end.
        if not any(pad):
            return x
        first = next(i for i, pair in enumerate(pairs) if any(pair))
        if x.ndim - first > 3:
            shape = [n + left + right for n, (left, right) in zip(x.shape, pairs)]
            require(math.prod(shape) <= 2**26, "Padded ONNX video exceeds limit")
            out = x.new_zeros(shape)
            out[
                tuple(slice(left, left + n) for n, (left, _) in zip(x.shape, pairs))
            ].copy_(x)
            return out
        return F.pad(x, [v for pair in reversed(pairs[first:]) for v in pair])
    if op == "ScatterND":
        require(a.get("reduction", b"none") == b"none")
        return _scatter(*args)
    if op in ("Conv", "MaxPool", "AveragePool"):
        rank = x.ndim - 2
        require(rank in (1, 2, 3), "Expected temporal, spatial or volumetric input")
        pads = a.get("pads", [0] * (2 * rank))
        stride = a.get("strides", [1] * rank)
        dilation = a.get("dilations", [1] * rank)
        require(
            len(pads) == 2 * rank
            and pads[:rank] == pads[rank:]
            and len(stride) == len(dilation) == rank
            and min(pads) >= 0
            and min(stride) > 0
            and min(dilation) > 0,
            "Expected symmetric padding and positive strides",
        )
        if op == "AveragePool":
            shape = a["kernel_shape"]
            require(
                len(shape) == rank
                and min(shape) > 0
                and a.get("ceil_mode", 0) == 0
                and a.get("count_include_pad", 0) in (0, 1)
                and all(p <= k // 2 for p, k in zip(pads, shape)),
                "Expected floor-mode average pooling",
            )
            pool = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)[rank - 1]
            return pool(
                x,
                shape,
                stride,
                pads[:rank],
                False,
                bool(a.get("count_include_pad", 0)),
            )
        if op == "MaxPool":
            require(len(a["kernel_shape"]) == rank)
            pool = (F.max_pool1d, F.max_pool2d, F.max_pool3d)[rank - 1]
            return pool(
                x,
                a["kernel_shape"],
                stride,
                pads[:rank],
                dilation,
                bool(a.get("ceil_mode", 0)),
            )
        weight = args[1]
        require(
            weight.ndim == x.ndim
            and tuple(a.get("kernel_shape", weight.shape[2:])) == weight.shape[2:]
        )
        bias = args[2] if len(args) > 2 else None
        conv = (F.conv1d, F.conv2d, F.conv3d)[rank - 1]
        return conv(x, weight, bias, stride, pads[:rank], dilation, a.get("group", 1))
    if op == "GlobalAveragePool":
        require(x.ndim >= 3)
        return x.mean(tuple(range(2, x.ndim)), keepdim=True)
    if op == "ReduceMean":
        require(len(args) == 1, "Explicit ReduceMean axes input is unsupported")
        return x.mean(
            tuple(a["axes"]) if "axes" in a else None,
            keepdim=bool(a.get("keepdims", 1)),
        )
    if op == "Relu":
        return x.relu()
    if op == "Sigmoid":
        return x.sigmoid()
    if op == "Tanh":
        return x.tanh()
    if op == "Pow":
        y = args[1]
        require(y.is_mps and y.dtype == torch.float32 and y.ndim == 0)
        return x.pow(y)
    if op == "HardSwish":
        return F.hardswish(x)
    if op == "HardSigmoid":
        return (a.get("alpha", 0.2) * x + a.get("beta", 0.5)).clamp(0.0, 1.0)
    if op == "Clip":
        require(len(args) == 3 and all(t.is_mps and t.ndim == 0 for t in args[1:]))
        return torch.minimum(torch.maximum(x, args[1]), args[2])
    if op == "MatMul":
        return x @ args[1]
    if op == "Gemm":
        y = args[1]
        require(x.ndim == y.ndim == 2)
        z = (x.T if a.get("transA") else x) @ (y.T if a.get("transB") else y)
        z = z * a.get("alpha", 1.0)
        if len(args) == 3:
            require(torch.broadcast_shapes(z.shape, args[2].shape) == z.shape)
            z = z + a.get("beta", 1.0) * args[2]
        return z
    if op == "Flatten":
        axis = a.get("axis", 1)
        require(-x.ndim <= axis <= x.ndim)
        if axis < 0:
            axis += x.ndim
        return x.reshape(x.shape[:axis].numel(), x.shape[axis:].numel())
    raise Unsupported("Unsupported ONNX operation " + op)


class ONNXGraph:
    """Load a trusted, single-input, single-output ONNX model for MPS inference."""

    def __init__(self, path, *, expected_sha256=None):
        import onnx

        path = Path(path)
        require(path.suffix == ".onnx", "Expected an ONNX graph")
        if expected_sha256 is None:
            model = onnx.load(path, load_external_data=False)
        else:
            import hashlib

            data = path.read_bytes()
            require(
                hashlib.sha256(data).hexdigest() == expected_sha256,
                "ONNX source mismatch",
            )
            model = onnx.load_model_from_string(data)
        g = model.graph
        require(
            [(o.domain, o.version) for o in model.opset_import]
            in ([("", 17)], [("", 18)])
            and not model.functions
            and not model.training_info
            and len(g.input) == len(g.output) == 1
            and not g.sparse_initializer,
            "Expected one dense ONNX opset 17 or 18 inference graph",
        )
        self.steps = []
        self.weights = {}
        self.uses = Counter()
        self.input = g.input[0].name
        self.output = g.output[0].name
        self.shapes = []
        self.tokens = g.input[0].type.tensor_type.elem_type == onnx.TensorProto.INT64
        for i, value in enumerate((g.input[0], g.output[0])):
            t = value.type.tensor_type
            expected = (
                onnx.TensorProto.INT64
                if i == 0 and self.tokens
                else onnx.TensorProto.FLOAT
            )
            require(t.elem_type == expected and t.HasField("shape"))
            if i == 0 and self.tokens:
                require(len(t.shape.dim) == 2, "Expected a batch of token IDs")
            self.shapes.append(
                tuple(
                    d.dim_value if d.HasField("dim_value") else d.dim_param
                    for d in t.shape.dim
                )
            )
        pending = {t.name: t for t in g.initializer}
        require(self.input not in pending, "Overridable initializers are unsupported")

        def literal(t):
            require(
                isinstance(t, onnx.TensorProto)
                and not t.external_data
                and t.data_location == onnx.TensorProto.DEFAULT,
                "External ONNX data is unsupported",
            )
            return torch.from_numpy(onnx.numpy_helper.to_array(t).copy())

        for node in g.node:
            op = node.op_type
            require(
                not node.domain
                and op in _ATTRIBUTES
                and len(node.output) == 1
                and node.output[0]
                and all(
                    name or (op == "Pad" and i == 2) or (op == "Resize" and i in (1, 2))
                    for i, name in enumerate(node.input)
                ),
                "Unsupported ONNX node " + op,
            )
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            require(
                attrs.keys() <= _ATTRIBUTES[op], "Unsupported ONNX attributes on " + op
            )
            if op == "Constant":
                require(
                    "value" in attrs and isinstance(attrs["value"], onnx.TensorProto)
                )
                pending[node.output[0]] = attrs["value"]
                continue
            if op == "ConstantOfShape":
                value = literal(attrs.get("value"))
                require(
                    value.shape == (1,) and value.dtype in (torch.float32, torch.int64)
                )
                attrs["value"] = (value.item(), value.dtype)
            # Fold scalar constants used to construct positional grid sizes.
            # No data-dependent shape computation on floating-point activations.
            if op == "Pow" and all(n in pending for n in node.input):
                require(len(node.input) == 2)
                x, y = (literal(pending[n]) for n in node.input)
                require(x.ndim == y.ndim == 0 and x.dtype == y.dtype == torch.float32)
                pending[node.output[0]] = onnx.numpy_helper.from_array(x.pow(y).numpy())
                continue
            if op == "Cast" and attrs.get("to") == 7 and node.input[0] in pending:
                val = literal(pending[node.input[0]])
                if val.dtype == torch.float32:
                    require(val.ndim == 0 and abs(float(val)) < 2**63)
                    pending[node.output[0]] = onnx.numpy_helper.from_array(
                        val.long().numpy()
                    )
                    continue
            self.steps.append((op, attrs, tuple(node.input), node.output[0]))
            self.uses.update(node.input)
        for t in pending.values():
            require(
                not t.external_data and t.data_location == onnx.TensorProto.DEFAULT,
                "External ONNX data is unsupported",
            )
        onnx.checker.check_model(model)
        for key, tensor in pending.items():
            value = literal(tensor)
            require(
                value.dtype in (torch.float32, torch.int64, torch.int32),
                "Unsupported ONNX tensor type",
            )
            # A static relative-position table can be larger than a live
            # index vector. Only read-only views may carry that extra space.
            if (
                value.dtype == torch.int64
                and value.ndim == 2
                and 65536 < value.numel() <= 2**18
            ):
                self.weights[key] = value
                continue
            self.weights[key] = (
                value.to("mps") if value.dtype == torch.float32 else _indices(value)
            )

    @torch.inference_mode()
    def __call__(self, x):
        symbols = {}

        def validate(t, shape, dtype=torch.float32):
            require(t.is_mps and t.dtype == dtype and t.ndim == len(shape))
            for actual, spec in zip(t.shape, shape):
                require(
                    actual > 0
                    and (
                        spec == ""
                        or actual
                        == (
                            spec
                            if type(spec) is int
                            else symbols.setdefault(spec, actual)
                        )
                    ),
                    "Unexpected ONNX dimension",
                )

        validate(x, self.shapes[0], torch.int64 if self.tokens else torch.float32)
        if self.tokens:
            require(x.numel() <= 65536, "Too many ONNX token indices")
            x = _indices(x.cpu())
            record("onnx/host_indices")
        state = {**self.weights, self.input: x, "": None}
        uses = self.uses.copy()
        for op, attrs, names, dest in self.steps:
            values = tuple(state[name] for name in names)
            large_table = False
            for i, t in enumerate(values):
                if t is not None and t.is_cpu and t.numel() > 65536:
                    require(
                        i == 0 and op in ("Identity", "Slice", "Shape"),
                        "Slice static ONNX index tables before use",
                    )
                    large_table = True
            state[dest] = _run(op, attrs, values)
            if state[dest].is_cpu:
                if large_table and state[dest].numel() > 65536:
                    require(
                        state[dest].numel() <= values[0].numel()
                        and state[dest].untyped_storage().data_ptr()
                        == values[0].untyped_storage().data_ptr(),
                        "Expected a read-only ONNX index view",
                    )
                else:
                    _indices(state[dest])
            for key in names:
                uses[key] -= 1
                if not uses[key] and key != self.output:
                    del state[key]
            record("onnx/" + op)
        result = state[self.output]
        validate(result, self.shapes[1])
        return result
