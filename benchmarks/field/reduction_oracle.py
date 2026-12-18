"""Interpret the locked straight-line and looped reductions with vectorized CPU tensors.

Never eval, import or call code from the corpus. A shape pass discovers
pointer extents, then a value pass computes results including padding.
"""

import ast
import operator
from functools import lru_cache

import torch

from benchmarks.compatibility.fetch import check
from benchmarks.field.reductions import INDEXED, PRELUDE, validate


@lru_cache(200)
def program(src, digest):
    check(PRELUDE + src, digest)
    args = validate(src)
    return args[: args.index("xnumel")], ast.parse(src).body[0].body


def reference(row, seed, rblock=128):
    indexed = row["digest"] == INDEXED
    pointers, body = program(row["src"], row["digest"])
    extent = dict.fromkeys(pointers, 0)
    tensors = {}
    expected = {}
    written = {}
    dtype = {
        "tl.int1": torch.bool,
        "tl.int32": torch.int32,
        "tl.int64": torch.int64,
        "tl.float32": torch.float32,
    }
    x = row["x"]
    bindings = {name: name for name in pointers}
    bindings.update(XBLOCK=x, RBLOCK=rblock, xnumel=x, rnumel=row["width"])
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
        ast.BitAnd: operator.and_,
        ast.Gt: operator.gt,
        ast.Lt: operator.lt,
        ast.Eq: operator.eq,
        ast.LtE: operator.le,
        ast.BitOr: operator.or_,
        ast.GtE: operator.ge,
        ast.NotEq: operator.ne,
    }

    def call(name, args, kwargs):
        if name == "tl.program_id":
            assert args == [0]
            return 0
        if name == "tl.arange":
            return torch.arange(*args, dtype=torch.int32)
        if name == "tl.full":
            shape, value, kind = args
            return torch.full(shape, value, dtype=kind)
        if name == "tl.debug_barrier":
            return
        if name == "tl.broadcast_to":
            return torch.broadcast_to(*args)
        if name == "tl.sum":
            return torch.sum(*args)
        if name == "tl.where":
            return torch.where(torch.as_tensor(args[0]), *args[1:])
        if name == "triton_helpers.max2":
            return torch.amax(*args)
        if name in (
            "triton_helpers.maximum",
            "triton_helpers.minimum",
            "libdevice.pow",
        ):
            left, right = (torch.as_tensor(a) for a in args)
            return {
                "triton_helpers.maximum": torch.maximum,
                "triton_helpers.minimum": torch.minimum,
                "libdevice.pow": torch.pow,
            }[name](left, right)
        if name == "float" and args in (["-inf"], ["nan"]):
            return float(args[0])
        if name in ("tl.load", "tl.store"):
            key, address = args[0]
            write = name == "tl.store"
            mask = args[1 + write] if len(args) > 1 + write else True
            if mask is None:
                mask = True
            if type(address) is int:
                address = torch.tensor(address, dtype=torch.int32)
            address, mask = torch.broadcast_tensors(
                torch.as_tensor(address), torch.as_tensor(mask)
            )
            assert (
                address.dtype in (torch.int32, torch.int64) and mask.dtype == torch.bool
            )
            index = address[mask].long()
            assert index.numel() and index.min() >= 0 and index.max() < 2**23
            extent[key] = max(extent[key], int(index.max()) + 1)
            if write:
                if tensors:
                    assert index.unique().numel() == index.numel()
                    if key not in expected:
                        expected[key] = tensors[key].clone()
                        written[key] = torch.zeros_like(tensors[key], dtype=torch.bool)
                    out = expected[key]
                    assert not written[key][index].any()
                    written[key][index] = True
                    out[index] = torch.broadcast_to(args[1], mask.shape)[mask]
                    expected[key] = out
                return
            if indexed and key == pointers[0]:
                result = torch.zeros(mask.shape, dtype=torch.int32)
                result[mask] = (
                    tensors[key][index]
                    if tensors
                    else ((index * 13 + seed) % 64 - 32).int()
                )
                return result
            result = torch.full(
                mask.shape, float(kwargs.get("other", 0.0)), dtype=torch.float32
            )
            result[mask] = tensors[key][index] if tensors else 1.0
            return result
        unary = {
            "tl_math.exp": torch.exp,
            "tl_math.log": torch.log,
            "tl_math.abs": torch.abs,
            "libdevice.isnan": torch.isnan,
            "libdevice.tanh": torch.tanh,
            "libdevice.log2": torch.log2,
            "libdevice.sqrt": torch.sqrt,
            "libdevice.rsqrt": torch.rsqrt,
            "libdevice.erf": torch.erf,
            "libdevice.nearbyint": torch.round,
            "libdevice.log1p": torch.log1p,
            "libdevice.expm1": torch.expm1,
            "tl.sigmoid": torch.sigmoid,
        }
        return unary[name](torch.as_tensor(args[0]))

    def value(n):
        if isinstance(n, ast.Name):
            return bindings[n.id]
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(value(a) for a in n.elts)
        if isinstance(n, ast.Slice):
            assert not (n.lower or n.upper or n.step)
            return slice(None)
        if isinstance(n, ast.Subscript):
            return value(n.value)[value(n.slice)]
        if isinstance(n, ast.Compare):
            assert len(n.ops) == 1
            return operators[type(n.ops[0])](value(n.left), value(n.comparators[0]))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Invert):
            return ~value(n.operand)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -value(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = value(n.left), value(n.right)
            if isinstance(a, str):
                assert a in pointers and isinstance(n.op, ast.Add)
                return a, b
            return operators[type(n.op)](a, b)
        if isinstance(n, ast.Attribute):
            if n.attr == "shape":
                return value(n.value).shape
            if n.attr == "dtype":
                return value(n.value).dtype
            return dtype[ast.unparse(n)]
        if isinstance(n, ast.Call):
            args = list(map(value, n.args))
            if isinstance(n.func, ast.Attribute) and n.func.attr == "to":
                return value(n.func.value).to(*args)
            return call(
                ast.unparse(n.func), args, {k.arg: value(k.value) for k in n.keywords}
            )
        raise ValueError(type(n).__name__)

    def run(lines=body):
        for line in lines:
            if isinstance(line, ast.For):
                assert 0 < bindings["rnumel"] <= 8192 and rblock in (32, 64, 128, 256)
                for offset in range(0, bindings["rnumel"], rblock):
                    bindings["roffset"] = offset
                    run(line.body)
                continue
            v = value(line.value)
            if isinstance(line, ast.Expr):
                continue
            dst = line.target if isinstance(line, ast.AnnAssign) else line.targets[0]
            bindings[dst.id] = v

    run()
    rng = torch.Generator().manual_seed(seed)
    for key in pointers:
        size = max(1, extent[key])
        if indexed and key == pointers[0]:
            tensors[key] = ((torch.arange(size) * 13 + seed) % 64 - 32).int()
        else:
            tensors[key] = torch.rand(size, generator=rng) * 0.5 + 0.25
    run()
    assert len(expected) == 1
    return [tensors[k] for k in pointers], [
        expected.get(k, tensors[k]) for k in pointers
    ]
