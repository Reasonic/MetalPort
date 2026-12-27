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
from .lane_layout import Prefix, Range, segments


@dataclass(frozen=True)
class Pointer:
    tensor: torch.Tensor
    offset: int = 0
    lanes: Range | None = None


@dataclass(frozen=True)
class Block:
    base: Pointer
    shape: tuple
    strides: tuple
    offsets: tuple
    block_shape: tuple
    order: tuple

    def __post_init__(self):
        require(type(self.base) is Pointer and self.base.lanes is None)
        for pair in (
            self.shape,
            self.strides,
            self.offsets,
            self.block_shape,
            self.order,
        ):
            require(
                type(pair) is tuple
                and len(pair) == len(self.shape)
                and all(type(x) is int for x in pair)
            )
        require(
            self.order in ((0,), (0, 1), (1, 0))
            and min(*self.shape, *self.strides, *self.block_shape) > 0
        )
        require(
            math.prod(self.block_shape) <= 65536
            and all(not d & (d - 1) for d in self.block_shape)
        )

    def window(self, checked):
        """Map just the explicitly bounded part of a block into storage."""
        require(
            type(checked) is tuple
            and all(type(x) is int and 0 <= x < len(self.shape) for x in checked)
            and len(set(checked)) == len(checked),
            "Invalid boundary dimensions",
        )
        slices = []
        offset = self.base.offset
        extent = []
        for axis, (o, n, s, stride) in enumerate(
            zip(self.offsets, self.block_shape, self.shape, self.strides)
        ):
            lo, hi = max(0, -o), min(n, s - o)
            require(
                axis in checked or (lo == 0 and hi == n),
                "Unmasked partial Triton block",
            )
            offset += (o + lo) * stride
            extent.append(hi - lo)
            slices.append(slice(lo, hi))
        if min(extent) <= 0:
            return None, tuple(slices)
        top = offset + sum((n - 1) * step for n, step in zip(extent, self.strides))
        require(0 <= offset <= top < self.base.tensor.numel(), "Block outside tensor")
        return torch.as_strided(
            self.base.tensor, tuple(extent), self.strides, offset
        ), tuple(slices)

    def view(self):
        return self.window(())[0]


def binary(op, x, y):
    if isinstance(op, ast.Add) and type(y) is Range and type(x) is int:
        x, y = y, x
    if type(x) is Pointer:
        if isinstance(op, ast.Add) and type(y) is Range and x.lanes is None:
            return Pointer(x.tensor, x.offset, y)
        require(isinstance(op, (ast.Add, ast.Sub)) and type(y) is int)
        offset = x.offset + (y if isinstance(op, ast.Add) else -y)
        require(-(2**31) <= offset < 2**31)
        return Pointer(x.tensor, offset, x.lanes)
    if type(x) is Range:
        require(type(y) is int and not x.modulus)
        if isinstance(op, ast.Lt):
            return x.prefix(y)
        if isinstance(op, ast.Mod):
            require(y > 0)
            return Range(x.start, x.size, x.step, y)
        if isinstance(op, ast.Add):
            return Range(x.start + y, x.size, x.step)
        if isinstance(op, ast.Mult):
            return Range(x.start * y, x.size, x.step * y)
        raise Unsupported("Unsupported lane expression")
    fn = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.GtE: operator.ge,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.Eq: operator.eq,
    }.get(type(op))
    require(fn and all(type(a) in (int, float, torch.Tensor) for a in (x, y)))
    if torch.is_tensor(x) and torch.is_tensor(y):
        require(math.prod(torch.broadcast_shapes(x.shape, y.shape)) <= 65536)
    return fn(x, y)


class Grid:
    def __init__(self, helpers=None, unique=()):
        self.helpers = helpers or {}
        self.unique = set(unique)
        self.spans = {}
        self.writes = {}
        self.masked_store = False
        self.reads = set()
        self.remaining = 1_000_000
        self.output_size = 0

    def vector(self, write, args, kw):
        p = args[0]
        require(type(p) is Pointer)
        values = args[2 if write else 1 :]
        options = ("mask",) if write else ("mask", "other")
        require(len(values) <= len(options) and set(kw) <= set(options))
        for key, value in zip(options, values):
            require(key not in kw)
            kw[key] = value
        mask = kw.get("mask")
        t = p.tensor
        lanes = p.lanes
        if lanes is None:
            require(not kw and 0 <= p.offset < t.numel(), "Invalid scalar access")
        plan = segments(lanes or Range(0, 1), mask, p.offset, t.numel())
        width = lanes.size if lanes else 1
        self.remaining -= len(plan)
        require(self.remaining > 0)
        key = t.untyped_storage().data_ptr()
        if key in self.unique and lanes is not None and not lanes.modulus:
            # A program may overwrite exactly the contiguous lanes it read.
            # The grid-wide no-overlap check then proves isolation across PIDs.
            spans = self.spans.setdefault(key, {})
            if plan:
                reads, stores = spans.setdefault(self.pid, (set(), set()))
                require(write or not stores, "Read after lane store")
                (stores if write else reads).add(plan)
        else:
            self.unique.discard(key)
        if write:
            value = args[1]
            require(
                type(value) is torch.Tensor
                and value.shape == ((width,) if lanes else ())
            )
            if not plan:
                self.masked_store = True
            for first, off, size, step in plan:
                dst = torch.as_strided(t, (size,), (step,), off)
                self.stage(dst, value.reshape(-1).narrow(0, first, size))
            return
        require(key in self.unique or key not in self.writes, "Read after block store")
        self.reads.add(key)
        if lanes is None:
            return t.view(-1)[p.offset]
        if "other" in kw:
            require(mask is not None and type(kw["other"]) in (float, int))
        if len(plan) == 1 and plan[0][2] == width:
            _, off, size, step = plan[0]
            return torch.as_strided(t, (size,), (step,), off)
        require(
            mask is None or mask.count == width or "other" in kw,
            "Masked load requires explicit fill",
        )
        out = t.new_full((width,), kw.get("other", 0))
        for first, off, size, step in plan:
            out.narrow(0, first, size).copy_(torch.as_strided(t, (size,), (step,), off))
        return out

    def call(self, name, args, kw):
        if name in self.helpers:
            helper = self.helpers[name]
            local = helper.sig.bind(*args, **kw).arguments
            require(
                all(type(x) in (float, int, bool, torch.Tensor) for x in local.values())
            )
            self.remaining -= 1
            require(self.remaining > 0)
            previous, self.env = self.env, local
            try:
                return self.expr(helper.body[0].value)
            finally:
                self.env = previous
        if name == "tl.make_block_ptr":
            return Block(*args, **kw)
        if name in ("tl.zeros", "tl.full"):
            if name == "tl.zeros":
                (shape,) = args
                value = 0.0
            else:
                if len(args) == 3:
                    require(not kw)
                    shape, value, dtype = args
                    kw = {"dtype": dtype}
                else:
                    shape, value = args
                require(type(value) in (int, float))
            require(
                type(shape) in (list, tuple)
                and len(shape) <= 2
                and all(type(x) is int and 0 < x <= 65536 for x in shape)
                and math.prod(shape) <= 65536
            )
            require(set(kw) == {"dtype"} and kw["dtype"] is torch.float32)
            return torch.full(shape, value, dtype=torch.float32, device="mps")
        if name == "tl.program_id" and not args and set(kw) == {"axis"}:
            args = [kw.pop("axis")]
        if name in ("tl.sum", "tl.max", "tl.min", "tl.cumsum"):
            keep = False if name == "tl.cumsum" else kw.pop("keep_dims", False)
            require(type(keep) is bool and len(args) in (1, 2))
            x = args[0]
            require(type(x) is torch.Tensor and 1 <= x.ndim <= 2)
            if len(args) == 2:
                dim = args[1]
            elif "axis" in kw:
                dim = kw.pop("axis")
            else:
                require(name != "tl.cumsum" and x.ndim == 1)
                dim = 0
            require(not kw and type(dim) is int and -x.ndim <= dim < x.ndim)
            if name == "tl.cumsum":
                require(x.dtype == torch.float32)
                return torch.cumsum(x, dim)
            require(x.dtype == torch.float32 or
                    (name != "tl.sum" and x.dtype == torch.float16))
            reduce = {"tl.sum": torch.sum, "tl.max": torch.amax, "tl.min": torch.amin}
            return reduce[name](x, dim, keepdim=keep)
        if name in ("tl.load", "tl.store") and args and type(args[0]) is Block:
            block = args[0]
            checked = kw.pop("boundary_check", ())
            padding = kw.pop("padding_option", "") if name == "tl.load" else ""
            require(
                not kw and padding in ("", "zero", "nan"),
                "Unsupported block access options",
            )
            tile, area = block.window(checked)
            self.unique.discard(block.base.tensor.untyped_storage().data_ptr())
            if name == "tl.load":
                require(len(args) == 1)
                key = block.base.tensor.untyped_storage().data_ptr()
                require(key not in self.writes, "Read after block store")
                self.reads.add(key)
                if tile is not None and tile.shape == block.block_shape:
                    return tile
                require(padding, "Partial block needs explicit padding")
                result = block.base.tensor.new_full(
                    block.block_shape, 0 if padding == "zero" else float("nan")
                )
                if tile is not None:
                    result[area].copy_(tile)
                return result
            require(
                len(args) == 2
                and torch.is_tensor(args[1])
                and args[1].shape == block.block_shape
            )
            if tile is not None:
                self.stage(tile, args[1][area])
            else:
                # An explicitly checked store can have no active lanes.
                self.masked_store = True
            return None
        if name in ("tl.load", "tl.store"):
            return self.vector(name == "tl.store", args, kw)
        ieee = False
        if name == "tl.dot":
            if "input_precision" in kw:
                require(
                    kw.pop("input_precision") == "ieee", "Expected IEEE input precision"
                )
                ieee = True
            elif "allow_tf32" in kw:
                require(kw.pop("allow_tf32") is False)
                ieee = True
            if "acc" in kw:
                require(len(args) == 2)
                args = [*args, kw.pop("acc")]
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
                and len(delta) == len(b.shape)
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
        if name in ("tl.sqrt", "tl.math.rsqrt", "tl.sigmoid", "tl.zeros_like"):
            (x,) = args
            require(type(x) is torch.Tensor and x.dtype == torch.float32)
            return {
                "tl.sqrt": torch.sqrt,
                "tl.math.rsqrt": torch.rsqrt,
                "tl.sigmoid": torch.sigmoid,
                "tl.zeros_like": torch.zeros_like,
            }[name](x)
        if name == "tl.trans":
            (x,) = args
            require(torch.is_tensor(x) and x.ndim == 2)
            return x.T
        if name == "tl.exp":
            (x,) = args
            require(torch.is_tensor(x) and x.dtype == torch.float32)
            return torch.exp(x)
        if name == "tl.dot":
            require(len(args) in (2, 3))
            a, b = args[:2]
            require(
                a.ndim == b.ndim == 2
                and a.dtype == b.dtype
                and (a.dtype == torch.float16 or (ieee and a.dtype == torch.float32))
                and a.shape[1] == b.shape[0]
                and a.shape[0] * b.shape[1] <= 65536
            )
            if len(args) == 3:
                acc = args[2]
                require(
                    type(acc) is torch.Tensor
                    and acc.dtype == torch.float32
                    and acc.shape == (a.size(0), b.size(1)),
                    "Expected matching FP32 accumulator",
                )
                return torch.addmm(acc, a.float(), b.float())
            return a.float() @ b.float()
        if name in ("tl.math.exp2", "tl.math.log2", "tl.exp2", "tl.log2"):
            (x,) = args
            require(type(x) is torch.Tensor and x.dtype == torch.float32)
            return (torch.exp2 if name.endswith("exp2") else torch.log2)(x)
        if name == "tl.maximum":
            a, b = args
            require(a.shape == b.shape)
            return torch.maximum(a, b)
        if name == "tl.where":
            condition, a, b = args
            if type(condition) is Prefix:
                require(
                    type(a) is torch.Tensor
                    and a.shape == (condition.width,)
                    and type(b) in (int, float)
                )
                result = a.clone()
                result[condition.count :].fill_(b)
                return result
            if type(a) is float and type(b) is float:
                require(
                    type(condition) is torch.Tensor and condition.dtype == torch.bool
                )
                return torch.where(condition, a, b)
            require(
                condition.dtype == torch.bool
                and torch.broadcast_shapes(a.shape, condition.shape) == a.shape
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
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            x = self.expr(n.operand)
            require(type(x) in (int, float, torch.Tensor))
            return -x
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
                if type(block) is Pointer:
                    return block.tensor.dtype
                require(type(block) is Block)
                return block.base.tensor.dtype
            kind = {
                "tl.int64": torch.int64,
                "tl.float32": torch.float32,
                "tl.float16": torch.float16,
            }.get(ast.unparse(n))
            require(kind is not None)
            return kind
        if isinstance(n, ast.BinOp):
            return binary(n.op, self.expr(n.left), self.expr(n.right))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            if (
                isinstance(n.ops[0], ast.IsNot)
                and isinstance(n.comparators[0], ast.Constant)
                and n.comparators[0].value is None
            ):
                require(type(self.expr(n.left)) is Pointer)
                return True
            return binary(n.ops[0], self.expr(n.left), self.expr(n.comparators[0]))
        if isinstance(n, ast.IfExp):
            cond = self.expr(n.test)
            require(type(cond) is bool)
            return self.expr(n.body if cond else n.orelse)
        if isinstance(n, ast.Subscript):
            val = self.expr(n.value)
            if type(val) is Range:
                require(val.step == 1 and not val.modulus)
                val = torch.arange(
                    val.start, val.start + val.size, device="mps", dtype=torch.int32
                )
            if (
                type(val) is torch.Tensor
                and val.ndim == 0
                and isinstance(n.slice, ast.Constant)
                and n.slice.value is None
            ):
                return val.unsqueeze(0)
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
                if type(val) is int and not kw and args == [torch.int64]:
                    require(-(2**63) <= val < 2**63)
                    return val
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
                isinstance(n, ast.Expr)
                and isinstance(n.value, ast.Constant)
                and type(n.value.value) is str
            ):
                continue
            if (
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Tuple)
            ):
                values = self.expr(n.value)
                targets = n.targets[0].elts
                require(
                    type(values) is tuple
                    and len(targets) == len(values)
                    and all(isinstance(t, ast.Name) for t in targets)
                )
                self.env.update((t.id, value) for t, value in zip(targets, values))
            elif (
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

    def stage(self, v, t):
        key = v.untyped_storage().data_ptr()
        require(
            (key not in self.reads or key in self.unique)
            and torch.is_tensor(t)
            and v.shape == t.shape,
            "Expected an independent output tile",
        )
        self.output_size += v.numel()
        require(self.output_size <= 2**24)
        items = self.writes.setdefault(key, [])
        result = t.to(v.dtype)
        # Track the physical spans independently of logical axis order.
        # Pitched and transposed tiles can alias across program instances.
        if v.is_contiguous():
            items.append((v.storage_offset(), v, result))
            return
        if v.ndim == 1:
            v, result = v[:, None], result[:, None]
        require(v.ndim == 2 and 1 in v.stride(), "Expected a contiguous tile axis")
        if v.stride(1) != 1:
            v, result = v.T, result.T
        self.remaining -= v.size(0)
        require(self.remaining > 0, "Too many tile spans")
        for row, source in zip(v.unbind(0), result.unbind(0)):
            items.append((row.storage_offset(), row, source))

    def commit(self):
        require(self.writes or self.masked_store, "No output tiles")
        mutated = self.reads.intersection(self.writes)
        for key in mutated:
            require(key in self.unique and key in self.spans, "Ambiguous tile alias")
            for reads, stores in self.spans[key].values():
                require(
                    len(stores) == 1
                    and reads == stores
                    and next(iter(stores))[0][3] == 1,
                    "Expected a matching in-place lane update",
                )
        for items in self.writes.values():
            end = 0
            for off, v, _ in sorted(items, key=lambda p: p[0]):
                require(off >= end, "Overlapping Triton tile stores")
                end = off + v.numel()
        # Snapshot views into any buffer about to change before the first copy.
        if mutated:
            for items in self.writes.values():
                for i, (off, v, result) in enumerate(items):
                    if result.untyped_storage().data_ptr() in mutated:
                        items[i] = (off, v, result.clone())
        for items in self.writes.values():
            for _, v, result in items:
                v.copy_(result)


class BlockKernel:
    def __init__(self, fn, helpers=None):
        self.helpers = helpers or {}
        a = fn.args
        decorator = fn.decorator_list[-1] if fn.decorator_list else None
        if isinstance(decorator, ast.Call):
            require(
                not decorator.args
                and len(decorator.keywords) == 1
                and decorator.keywords[0].arg == "do_not_specialize"
            )
            value = decorator.keywords[0].value
            require(
                isinstance(value, ast.List)
                and all(
                    isinstance(e, ast.Constant) and e.value in {x.arg for x in a.args}
                    for e in value.elts
                )
            )
            decorator = decorator.func
        require(
            not (a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults)
            and sum(1 for _ in ast.walk(fn)) <= 4096
            and len(fn.decorator_list) == 1
            and ast.unparse(decorator) == "triton.jit"
        )
        self.sig = Signature(
            Parameter(v.arg, Parameter.POSITIONAL_OR_KEYWORD) for v in a.args
        )
        self.body = fn.body

    def geometry(self, grid, args, options):
        named = {
            k: v for k, v in options.items() if k not in ("num_warps", "num_stages")
        }
        bound = self.sig.bind(*args, **named).arguments
        return geometry(grid(dict(bound)) if callable(grid) else grid)

    def tile_trial(self, grid, args, options):
        """Measure complete checked launches on private storage only."""
        from statistics import median
        from time import perf_counter

        require(torch.is_inference_mode_enabled())
        values = self.sig.bind(
            *args,
            **{
                k: v for k, v in options.items() if k not in ("num_warps", "num_stages")
            },
        ).arguments
        launch_options = {
            k: v for k, v in options.items() if k in ("num_warps", "num_stages")
        }
        pairs = []
        for key, t in values.items():
            if type(t) is torch.Tensor:
                require(
                    t.is_mps
                    and t.storage_offset() == 0
                    and not t.is_neg()
                    and t.numel() <= 2**26
                )
                values[key] = torch.empty_like(t)
                pairs.append((values[key], t))
        times = []
        for _ in range(4):
            for buf, t in pairs:
                buf.copy_(t)
            torch.mps.synchronize()
            start = perf_counter()
            self[grid](**values, **launch_options)
            torch.mps.synchronize()
            times.append(perf_counter() - start)
        # Compare bits, including any untouched padding in empty_like outputs.
        return median(times[1:]), [
            buf.reshape(-1).view(torch.uint8) for buf, _ in pairs
        ]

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
            from collections import Counter

            storage = Counter(
                p.tensor.untyped_storage().data_ptr()
                for p in env.values()
                if type(p) is Pointer
            )
            work = Grid(self.helpers, (k for k, n in storage.items() if n == 1))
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


def device_helpers(definitions):
    """Link leaf arithmetic JIT functions. No imports, recursion or side effects."""
    helpers = {}
    for name, fn in definitions.items():
        if (
            len(fn.body) != 1
            or not isinstance(fn.body[0], ast.Return)
            or len(fn.decorator_list) != 1
        ):
            continue
        calls = {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
        if calls <= {
            "tl.sigmoid",
            "tl.exp",
            "tl.sqrt",
            "tl.math.rsqrt",
            "tl.maximum",
            "tl.where",
        }:
            helpers[name] = BlockKernel(fn)
    return helpers


def bind_tiles(fn, helpers=None):
    """Bind a checked definition, including literal Triton tuning grids."""
    from copy import copy
    from .tune import Autotuner, options

    if len(fn.decorator_list) == 1:
        return BlockKernel(fn, helpers)
    require(len(fn.decorator_list) == 2)
    raw = copy(fn)
    raw.decorator_list = fn.decorator_list[-1:]
    kernel = BlockKernel(raw, helpers)
    constants = {
        a.arg
        for a in fn.args.args
        if a.annotation and ast.unparse(a.annotation) == "tl.constexpr"
    }
    return Autotuner(kernel, options(fn.decorator_list[0], kernel.sig, constants))
