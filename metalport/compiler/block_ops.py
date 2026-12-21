"""Opt-in lowering of rectangular Triton programs to bounded MPS tensor tiles.

Interpret scalar control on the host. Never execute the input function or
extract device values to decide control flow. Stores are validated for the
entire grid and published only after the last program has succeeded.
"""

import ast
import itertools
import math
import operator
from dataclasses import dataclass
from inspect import Parameter, Signature

import torch

from ..runtime import Unsupported, record
from .ir import require
from .launch import geometry


@dataclass(frozen=True)
class Pointer:
    tensor: torch.Tensor
    offset: int = 0
    length: int = 0


@dataclass(frozen=True)
class Range:
    start: int
    size: int


@dataclass(frozen=True)
class Block:
    base: Pointer
    shape: tuple
    strides: tuple
    offsets: tuple
    block_shape: tuple
    order: tuple

    def __post_init__(self):
        require(type(self.base) is Pointer and not self.base.length)
        for pair in (
            self.shape,
            self.strides,
            self.offsets,
            self.block_shape,
            self.order,
        ):
            require(
                type(pair) is tuple
                and len(pair) == 2
                and all(type(x) is int for x in pair)
            )
        require(
            self.order in ((0, 1), (1, 0))
            and min(*self.shape, *self.strides, *self.block_shape) > 0
        )
        require(
            math.prod(self.block_shape) <= 65536
            and all(not d & (d - 1) for d in self.block_shape)
        )

    def view(self):
        require(
            all(
                0 <= o and o + b <= s
                for o, b, s in zip(self.offsets, self.block_shape, self.shape)
            ),
            "Unmasked partial Triton block",
        )
        offset = self.base.offset + sum(
            o * s for o, s in zip(self.offsets, self.strides)
        )
        top = offset + sum((b - 1) * s for b, s in zip(self.block_shape, self.strides))
        require(0 <= offset <= top < self.base.tensor.numel(), "Block outside tensor")
        return torch.as_strided(
            self.base.tensor, self.block_shape, self.strides, offset
        )


def view(p):
    if type(p) is Block:
        return p.view()
    require(
        type(p) is Pointer
        and p.length > 0
        and 0 <= p.offset <= p.tensor.numel() - p.length,
        "Expected an in-bounds contiguous range",
    )
    return p.tensor.view(-1).narrow(0, p.offset, p.length)


def binary(op, x, y):
    if isinstance(op, ast.Add):
        if type(x) is Pointer and not x.length:
            if type(y) is Range:
                return Pointer(x.tensor, x.offset + y.start, y.size)
            require(type(y) is int)
            return Pointer(x.tensor, x.offset + y)
        if type(y) is Range and type(x) is int:
            return Range(x + y.start, y.size)
    fn = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.GtE: operator.ge,
        ast.Eq: operator.eq,
    }.get(type(op))
    require(fn and all(type(a) in (int, float, torch.Tensor) for a in (x, y)))
    if torch.is_tensor(x) and torch.is_tensor(y):
        require(math.prod(torch.broadcast_shapes(x.shape, y.shape)) <= 65536)
    return fn(x, y)


class Grid:
    def __init__(self):
        self.writes = {}
        self.reads = set()
        self.remaining = 1_000_000
        self.output_size = 0

    def call(self, name, args, kw):
        if name == "tl.make_block_ptr":
            return Block(*args, **kw)
        if name == "tl.zeros":
            (shape,) = args
            require(
                type(shape) in (list, tuple)
                and 1 <= len(shape) <= 2
                and all(type(x) is int and 0 < x <= 65536 for x in shape)
                and math.prod(shape) <= 65536
            )
            require(set(kw) == {"dtype"} and kw["dtype"] is torch.float32)
            return torch.zeros(shape, dtype=torch.float32, device="mps")
        if name in ("tl.sum", "tl.max") and len(args) == 1 and set(kw) == {"axis"}:
            args.append(kw.pop("axis"))
        ieee = name == "tl.dot" and "allow_tf32" in kw
        if ieee:
            require(kw.pop("allow_tf32") is False)
        require(not kw)
        if name == "tl.cdiv":
            x, y = args
            require(type(x) is type(y) is int and 0 <= x <= 2**31 - 1 - y and y > 0)
            return (x + y - 1) // y
        if name == "tl.program_id":
            (axis,) = args
            require(type(axis) is int and 0 <= axis < 3)
            return self.pid[axis]
        if name == "tl.advance":
            b, delta = args
            require(
                type(b) is Block
                and type(delta) is tuple
                and len(delta) == 2
                and all(type(d) is int for d in delta)
            )
            return Block(
                b.base,
                b.shape,
                b.strides,
                tuple(i + j for i, j in zip(b.offsets, delta)),
                b.block_shape,
                b.order,
            )
        if name == "tl.arange":
            lo, hi = args
            require(
                type(lo) is type(hi) is int
                and lo == 0
                and 0 < hi <= 65536
                and hi & (hi - 1) == 0
            )
            return Range(lo, hi)
        if name == "tl.load":
            (p,) = args
            v = view(p)
            key = v.untyped_storage().data_ptr()
            require(key not in self.writes, "Read after block store")
            self.reads.add(key)
            return v
        if name == "tl.store":
            p, t = args
            v = view(p)
            key = v.untyped_storage().data_ptr()
            require(
                key not in self.reads
                and v.is_contiguous()
                and torch.is_tensor(t)
                and v.shape == t.shape,
                "Expected an independent contiguous output tile",
            )
            self.output_size += v.numel()
            require(self.output_size <= 2**24)
            self.writes.setdefault(key, []).append(
                (v.storage_offset(), v, t.to(v.dtype))
            )
            return None
        if name == "tl.dot":
            a, b = args
            require(
                a.ndim == b.ndim == 2
                and a.dtype == b.dtype
                and (a.dtype == torch.float16 or (ieee and a.dtype == torch.float32))
                and a.shape[1] == b.shape[0]
                and a.shape[0] * b.shape[1] <= 65536
            )
            return a.float() @ b.float()
        if name in ("tl.sum", "tl.max"):
            x, dim = args
            require(
                type(dim) is int
                and 0 <= dim < x.ndim
                and x.dtype in (torch.float16, torch.float32)
            )
            require(name != "tl.sum" or x.dtype == torch.float32)
            return (torch.sum if name == "tl.sum" else torch.amax)(x, dim)
        if name in ("tl.math.exp2", "tl.math.log2"):
            (x,) = args
            require(x.dtype == torch.float32)
            return (torch.exp2 if name.endswith("exp2") else torch.log2)(x)
        if name == "tl.maximum":
            a, b = args
            require(a.shape == b.shape)
            return torch.maximum(a, b)
        if name == "tl.where":
            condition, a, b = args
            require(
                condition.dtype == torch.bool
                and a.shape == condition.shape
                and type(b) in (int, float)
            )
            return torch.where(condition, a, b)
        if name == "float":
            (val,) = args
            require(type(val) is str and val in ("inf", "-inf"))
            return float(val)
        raise Unsupported("Unsupported block operation " + name)

    def expr(self, n):
        if isinstance(n, ast.Name):
            return self.env[n.id]
        if isinstance(n, ast.Constant):
            require(type(n.value) in (int, float, bool, str))
            return n.value
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(self.expr(e) for e in n.elts)
        if isinstance(n, ast.Attribute):
            if n.attr == "dtype" and isinstance(n.value, ast.Name):
                t = self.expr(n.value)
                require(type(t) is torch.Tensor)
                return t.dtype
            if (
                n.attr == "element_ty"
                and isinstance(n.value, ast.Attribute)
                and n.value.attr == "dtype"
            ):
                block = self.expr(n.value.value)
                require(type(block) is Block)
                return block.base.tensor.dtype
            kind = {"tl.float32": torch.float32, "tl.float16": torch.float16}.get(
                ast.unparse(n)
            )
            require(kind is not None)
            return kind
        if isinstance(n, ast.BinOp):
            return binary(n.op, self.expr(n.left), self.expr(n.right))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            return binary(n.ops[0], self.expr(n.left), self.expr(n.comparators[0]))
        if isinstance(n, ast.IfExp):
            cond = self.expr(n.test)
            require(type(cond) is bool)
            return self.expr(n.body if cond else n.orelse)
        if isinstance(n, ast.Subscript):
            val = self.expr(n.value)
            if type(val) is Range:
                val = torch.arange(
                    val.start, val.start + val.size, device="mps", dtype=torch.int32
                )
            require(
                type(val) is torch.Tensor
                and val.ndim == 1
                and isinstance(n.slice, ast.Tuple)
            )
            indices = ast.unparse(n.slice)
            require(indices in ("(:, None)", "(None, :)"))
            return val.unsqueeze(1 if indices == "(:, None)" else 0)
        if isinstance(n, ast.Call):
            args = [self.expr(a) for a in n.args]
            kw = {k.arg: self.expr(k.value) for k in n.keywords}
            if isinstance(n.func, ast.Attribute) and n.func.attr == "to":
                val = self.expr(n.func.value)
                require(
                    not kw
                    and len(args) == 1
                    and (args[0] is torch.float16 or args[0] is torch.float32)
                    and type(val) is torch.Tensor
                )
                return val.to(args[0])
            return self.call(ast.unparse(n.func), args, kw)
        raise Unsupported("Unsupported Triton expression")

    def run(self, stmts):
        for n in stmts:
            self.remaining -= 1
            require(self.remaining > 0, "Triton block budget exceeded")
            if (
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
            ):
                self.env[n.targets[0].id] = self.expr(n.value)
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                self.env[n.target.id] = binary(
                    n.op, self.expr(n.target), self.expr(n.value)
                )
            elif isinstance(n, ast.If):
                pred = self.expr(n.test)
                require(type(pred) is bool)
                self.run(n.body if pred else n.orelse)
            elif (
                isinstance(n, ast.For)
                and isinstance(n.target, ast.Name)
                and not n.orelse
            ):
                require(
                    isinstance(n.iter, ast.Call)
                    and ast.unparse(n.iter.func) == "range"
                    and not n.iter.keywords
                )
                bounds = [self.expr(a) for a in n.iter.args]
                require(
                    all(type(v) is int for v in bounds) and len(range(*bounds)) <= 4096
                )
                for i in range(*bounds):
                    self.env[n.target.id] = i
                    self.run(n.body)
            elif isinstance(n, ast.Expr):
                require(
                    isinstance(n.value, ast.Call)
                    and ast.unparse(n.value.func) == "tl.store"
                )
                self.expr(n.value)
            else:
                raise Unsupported("Unsupported Triton statement")

    def commit(self):
        require(self.writes, "No output tiles")
        for items in self.writes.values():
            end = 0
            for off, v, _ in sorted(items, key=lambda p: p[0]):
                require(off >= end, "Overlapping Triton tile stores")
                end = off + v.numel()
        for items in self.writes.values():
            for _, v, result in items:
                v.copy_(result)


class BlockKernel:
    def __init__(self, fn):
        a = fn.args
        require(
            not (a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults)
            and sum(1 for _ in ast.walk(fn)) <= 4096
            and [ast.unparse(d) for d in fn.decorator_list] == ["triton.jit"]
        )
        self.sig = Signature(
            Parameter(v.arg, Parameter.POSITIONAL_OR_KEYWORD) for v in a.args
        )
        self.body = fn.body

    def __getitem__(self, shape):
        def launch(*args, **kwargs):
            require(
                torch.is_inference_mode_enabled()
                and not torch.is_autocast_enabled("mps")
            )
            for key in ("num_warps", "num_stages"):
                v = kwargs.pop(key, 1)
                require(
                    type(v) is int
                    and (
                        v in (1, 2, 4, 8, 16, 32)
                        if key == "num_warps"
                        else 1 <= v <= 16
                    )
                )
            bound = self.sig.bind(*args, **kwargs).arguments
            dims = geometry(shape(dict(bound)) if callable(shape) else shape)
            require(math.prod(dims) <= 4096)
            env = {}
            for k, v in bound.items():
                if type(v) is torch.Tensor:
                    require(
                        v.is_mps
                        and v.is_contiguous()
                        and v.storage_offset() == 0
                        and not v.is_neg()
                        and v.dtype in (torch.float16, torch.float32)
                        and 0 < v.numel() <= 2**26
                    )
                    env[k] = Pointer(v)
                else:
                    require(
                        type(v) in (int, float, bool)
                        and math.isfinite(v)
                        and abs(v) < 2**31
                    )
                    env[k] = v
            work = Grid()
            try:
                for work.pid in itertools.product(*(range(n) for n in dims)):
                    work.env = env.copy()
                    work.run(self.body)
                work.commit()
            except (
                TypeError,
                KeyError,
                ValueError,
                AttributeError,
                IndexError,
                ArithmeticError,
            ) as e:
                raise Unsupported(f"Invalid Triton block operands: {e}") from e
            record("compiler/triton_blocks_mps")

        return launch
