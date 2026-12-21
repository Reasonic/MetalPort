"""Fixed-shape inference lowering for native MPSGraph replay."""

import ctypes as C
import math

import torch

from .graph import _Capture, _KINDS, _Node
from .runtime import Unsupported


def require(ok, reason="Unsupported inference graph operation"):
    if not ok:
        raise Unsupported(reason)


def axis(i, n):
    require(-n <= i < n)
    return i % n


def allocate(shape, like, dtype=None):
    dtype = dtype or like.dtype
    require(
        len(shape) <= 5
        and all(d > 0 for d in shape)
        and math.prod(shape) < 2**29
        and dtype in _KINDS,
        "Invalid graph allocation",
    )
    return torch.empty(shape, device=like.device, dtype=dtype)


class InferenceCapture(_Capture):
    extended = True
    random_dtypes = (torch.float32,)

    def __init__(self):
        super().__init__()
        self.views = {}
        self.aliased = set()
        self.inputs = set()
        self.outputs = None
        self.returned = set()
        self.bounds = {}
        self.integer_sources = {}
        self.constants = {}
        self.static_buffers = {}
        self.predicates = {}
        self.guards = []
        self._branch_depth = 0
        self._private = set()
        self._private_views = set()

    def conditional(self, predicate, true_fn, false_fn, operands):
        require(
            type(predicate) is torch.Tensor
            and predicate.dtype == torch.bool
            and predicate.numel() == 1
            and predicate.ndim <= 1
            and isinstance(operands, tuple)
            and all(isinstance(v, torch.Tensor) for v in operands)
            and callable(true_fn)
            and callable(false_fn),
            "Expected a scalar Boolean predicate and two pure tensor branches",
        )
        pred = self.node(predicate)
        for v in operands:
            self.node(v)
        header = len(self.nodes)
        self.nodes.append(_Node())  # filled after checking both arms
        self._branch_depth += 1
        try:

            def trace(fn):
                start = len(self.nodes)
                saved = set(self.written)
                views = set(self.views) | set(self.transposed)
                result = fn(*operands)
                single = type(result) is torch.Tensor
                items = (result,) if single else result
                require(
                    type(items) is tuple
                    and items
                    and all(type(t) is torch.Tensor for t in items),
                    "Branches must return a tensor or flat tuple of tensors",
                )
                indices = tuple(self.node(t) for t in items)
                ptrs = {self.register(t) for t in items}
                require(
                    min(indices) >= start
                    and len(ptrs) == len(items)
                    and ptrs <= self.written - saved
                    and not self.guards
                    and not self.bounds
                    and all(
                        n.op not in (0, 26, 27, 30, 31) for n in self.nodes[start:]
                    ),
                    "Branches require fresh results, explicit operands and no guards or RNG",
                )
                # These values live only in their arm. Never bind them as
                # graph outputs or let one branch reference the other's data.
                for n in self.nodes[start:]:
                    n.ptr = None
                self._private.update(self.written - saved)
                self._private_views.update(
                    (self.views.keys() | self.transposed.keys()) - views
                )
                self.written = saved
                return single, items, indices

            single, yes, left = trace(true_fn)
            middle = len(self.nodes)
            other_single, no, right = trace(false_fn)
        finally:
            self._branch_depth -= 1
        require(
            single == other_single
            and len(yes) == len(no)
            and all(x.shape == y.shape and x.dtype == y.dtype for x, y in zip(yes, no)),
            "Branch output metadata must match",
        )
        with torch._C._DisableTorchDispatch():
            outputs = tuple(allocate(x.shape, x) for x in yes)
        # The header points to both arms. Additional result descriptors
        # immediately follow the second arm, outside its execution range.
        self.emit(
            outputs[0],
            40,
            pred,
            third=middle,
            axis=len(self.nodes),
            offset=left[0],
            mask=right[0],
        )
        self.nodes[header] = self.nodes.pop()
        self.latest[self.register(outputs[0])] = header
        for t, a, b in zip(outputs[1:], left[1:], right[1:]):
            self.emit(t, 41, offset=a, mask=b)
        return outputs[0] if single else outputs

    def retain(self, outputs):
        items = outputs if isinstance(outputs, (tuple, list)) else [outputs]
        require(
            items and all(isinstance(t, torch.Tensor) for t in items),
            "Return a tensor or a flat sequence of tensors from capture",
        )
        self.returned = {id(t) for t in items}
        self.outputs = {t.untyped_storage().data_ptr() for t in items}
        require(
            not (self.outputs & self._private or self.returned & self._private_views),
            "Branch tensor escaped",
        )
        require(self.outputs <= self.written, "Graph outputs must be computed tensors")

    def finish(self):
        if self.outputs is None:
            return
        # Only externally visible results and input updates need Metal bindings.
        keep = self.inputs | self.outputs
        for node in self.nodes:
            if node.ptr not in keep:
                node.ptr = None
        self.bindings = {p: pair for p, pair in self.bindings.items() if p in keep}
        self.written.intersection_update(keep)
        visible = self.returned | {id(x) for x, _, _ in self.guards}
        self.transposed = {k: v for k, v in self.transposed.items() if k in visible}
        self.views = {k: v for k, v in self.views.items() if k in visible}
        self.constants.clear()
        self.static_buffers.clear()
        self.predicates.clear()

    def register(self, t):
        if self._private or self._private_views:
            require(
                id(t) not in self._private_views
                and t.untyped_storage().data_ptr() not in self._private,
                "Branch tensor escaped",
            )
        if id(t) in self.views:
            return self.views[id(t)][2]
        return super().register(t)

    def node(self, t, op=0, a=-1, b=-1):
        require(id(t) not in self._private_views, "Branch view escaped")
        if id(t) in self.constants:
            require(not op and t.is_mps)
            if id(t) not in self.static_buffers:
                self.static_buffers[id(t)] = t.clone(
                    memory_format=torch.contiguous_format
                )
            t = self.static_buffers[id(t)]
        if id(t) in self.views:
            require(not op, "Mutation through graph view")
            return self.views[id(t)][1]
        ptr = self.register(t)
        if not op and ptr not in self.latest:
            self.inputs.add(ptr)
        if op:
            require(ptr not in self.aliased, "Write after graph view")
        return super().node(t, op, a, b)

    def view(self, x, v, op, dim=0, offset=0):
        if x is v:
            return v
        require(0 < v.numel() < 2**29 and 1 <= v.ndim <= 5)
        a = self.node(x)
        ptr = self.register(x)
        require(v.untyped_storage().data_ptr() == ptr)
        self.aliased.add(ptr)
        self.views[id(v)] = (
            v,
            len(self.nodes),
            ptr,
            (v.shape, v.stride(), v.storage_offset()),
        )
        self.nodes.append(
            _Node(
                op,
                a,
                -1,
                v.ndim,
                v.element_size(),
                _KINDS[v.dtype],
                (C.c_int * 5)(*v.shape),
                None,
                0,
                0,
                dim,
                offset,
            )
        )
        return v

    def emit(self, t, op, a=-1, b=-1, **fields):
        n = self.node(t, op, a, b)
        for key, val in fields.items():
            setattr(self.nodes[n], key, val)
        return t

    def indices(self, ids, limit):
        require(ids.dtype in (torch.int64, torch.int32) and ids.numel() <= 4096)
        ix = self.node(ids)
        source = self.integer_sources.get(ix, self.static_buffers.get(id(ids), ids))
        origin = ix
        if id(ids) in self.views:
            source = self.bindings[self.register(ids)][0]
            while self.nodes[origin].op in (15, 16, 17, 18):
                origin = self.nodes[origin].left
            require(source.numel() <= 32768)
        require(
            self.register(source) in self.inputs
            and id(source) not in self.views
            and (self.nodes[origin].op == 0 or ix in self.integer_sources),
            "Indices require checked external storage",
        )
        self.bounds[id(source)] = (
            source,
            min(limit, self.bounds.get(id(source), (None, limit))[1]),
        )
        return ix

    def verify(self, *, replay=False):
        super().verify(replay=replay)
        for v, _, ptr, meta in self.views.values():
            require(
                v.untyped_storage().data_ptr() == ptr
                and meta == (v.shape, v.stride(), v.storage_offset())
            )
        if replay:
            for x, val, expected in self.guards:
                require(
                    bool((x == val).all()) == expected,
                    "Graph branch changed. Recapture required",
                )
        if replay and self.bounds:
            # Validate all incoming indices before enqueueing any mutable work.
            items = list(self.bounds.values())
            values = torch.cat([x.reshape(-1).long() for x, _ in items]).cpu().tolist()
            pos = 0
            for x, limit in items:
                end = pos + x.numel()
                require(
                    all(0 <= i < limit for i in values[pos:end]),
                    "Graph index out of bounds",
                )
                pos = end

    def attention(
        self,
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        require(not dropout_p and not (is_causal and attn_mask is not None))
        a, b, c = (self.node(t) for t in (q, k, v))
        require(
            q.ndim == k.ndim == v.ndim == 4
            and k.shape[:-1] == v.shape[:-1]
            and v.size(-1) <= 256
            and q.dtype == k.dtype == v.dtype
            and q.is_floating_point()
            and q.size(0) == k.size(0)
            and q.size(-1) == k.size(-1)
            and (q.size(1) == k.size(1) or (enable_gqa and q.size(1) % k.size(1) == 0))
            and max(q.size(2), k.size(2)) <= 4096
            and q.size(-1) <= 256
            and q.numel() // q.size(-1) * k.size(2) <= 2**26
            and max(k.numel(), v.numel()) * (q.size(1) // k.size(1)) <= 2**26
        )
        if scale is None:
            scale = q.size(-1) ** -0.5
        require(math.isfinite(scale) and abs(scale) <= 65536)
        mask = 0
        if attn_mask is not None:
            target = (*q.shape[:-1], k.size(-2))
            require(
                attn_mask.dtype in (q.dtype, torch.float32, torch.bool)
                and 1 <= attn_mask.ndim <= 4
                and torch.broadcast_shapes(target, attn_mask.shape) == target
            )
            mask = 1 + self.node(attn_mask)
        narrow = (
            mask
            and q.dtype != torch.float32
            and attn_mask.dtype in (torch.bool, q.dtype)
            and torch.version.git_version.startswith("5811a8d7")
        )
        return self.emit(
            allocate((*q.shape[:-1], v.size(-1)), q),
            13 if is_causal else 12,
            a,
            b,
            third=c,
            scalar=scale,
            mask=mask,
            axis=int(narrow),
        )

    def binary(self, name, x, y, *, alpha=1):
        require(alpha == 1)
        a = self.node(x)
        op = {"add": 1, "sub": 2, "mul": 3}[name.split(".")[1].rstrip("_")]
        if type(y) in (int, float):
            scalar_result = x.ndim == 0
            require(math.isfinite(y) and abs(y) <= 2**24)
            require(
                x.is_floating_point()
                or (type(y) is int and x.dtype in (torch.int32, torch.int64))
            )
            y = self.emit(allocate(() if scalar_result else (1,), x), 29, scalar=y)
        if x.is_floating_point() and y.dtype == torch.bool:
            y = self.emit(allocate(y.shape, y, x.dtype), 19, self.node(y))
        require(x.dtype == y.dtype and x.dtype != torch.bool)
        b = self.node(y)
        shape = torch.broadcast_shapes(x.shape, y.shape)
        if "_." in name:
            require(
                type(x) is torch.Tensor
                and (shape == x.shape or x.ndim == 0 and shape == (1,))
            )
            out = x
        else:
            out = allocate(shape, x)
        result = self.emit(out, op, a, b)
        # Transformers static caches use arange(1) + a scalar sequence counter.
        if (
            op == 1
            and id(x) in self.static_buffers
            and x.shape == (1,)
            and self.static_buffers[id(x)].item() == 0
            and self.nodes[b].op == 0
            and y.ndim == 0
            and y.dtype == torch.int64
        ):
            self.integer_sources[self.node(result)] = y
        return result

    def constant(self, name, args, kwargs):
        # Evaluate only expressions derived from literal ranges and scalar constants.
        # A tensor supplied by the caller must stay a dynamic graph input.
        if name in ("aten.arange.default", "aten.arange.start"):
            require(
                all(type(i) is int and abs(i) < 2**24 for i in args)
                and kwargs.get("dtype", torch.int64) == torch.int64
                and not kwargs.get("pin_memory")
                and args[-1] - (args[0] if len(args) > 1 else 0) <= 32768
            )
        elif name == "aten.full.default":
            require(
                str(kwargs.get("device")) in ("mps", "mps:0")
                and math.prod(args[0]) <= 2**24
                and not kwargs.get("pin_memory", False)
            )
        elif name == "aten.lift_fresh.default":
            require(args[0].device.type == "cpu" and args[0].ndim == 0)
        elif not args or id(args[0]) not in self.constants:
            return None
        elif name == "aten.is_nonzero.default":
            return bool(args[0])
        elif name == "aten.mul_.Tensor":
            # Never mutate a tensor owned by the caller or an already bound constant.
            require(
                id(args[1]) in self.constants
                and args[0].is_mps
                and all(
                    t.untyped_storage().data_ptr()
                    != args[0].untyped_storage().data_ptr()
                    for key, t in self.constants.items()
                    if key in self.static_buffers
                )
            )
        elif name == "aten.index.Tensor":
            if not all(i is None or id(i) in self.constants for i in args[1]):
                return None
        elif name == "aten.add_.Tensor" and type(args[1]) is int and args[1] == 0:
            return args[0]
        elif name not in {
            "aten.unsqueeze.default",
            "aten.numpy_T.default",
            "aten.transpose.int",
            "aten.sub.Tensor",
            "aten.abs.default",
            "aten.le.Scalar",
            "aten.le.Tensor",
            "aten.ge.Scalar",
            "aten.__and__.Tensor",
            "aten.add.Tensor",
            "aten.to.device",
            "aten.eq.Scalar",
            "aten.all.default",
            "aten.eq.Tensor",
            "aten.logical_not.default",
            "aten.to.dtype_layout",
            "aten.to.dtype",
            "aten.detach_.default",
            "aten.detach.default",
            "aten.repeat.default",
            "aten.slice.Tensor",
            "aten.diff.default",
            "aten.ne.Scalar",
            "aten.cumsum.default",
            "aten.new_ones.default",
            "aten.select.int",
            "aten.bitwise_and.Tensor",
            "aten.alias.default",
            "aten.expand.default",
            "aten.view.default",
            "aten.reshape.default",
            "aten.gt.Scalar",
            "aten.triu.default",
            "aten.gt.Tensor",
        } or any(
            isinstance(t, torch.Tensor) and id(t) not in self.constants
            for t in args[1:]
        ):
            return None
        _, op, overload = name.split(".")
        result = getattr(getattr(torch.ops.aten, op), overload)(*args, **kwargs)
        require(result.numel() <= 2**24 and result.device.type in ("cpu", "mps"))
        self.constants[id(result)] = result
        return result

    def convolution(
        self, x, w, bias=None, stride=(1,), padding=(0,), dilation=(1,), groups=1
    ):
        one = x.ndim == 3
        require(
            x.is_floating_point()
            and x.ndim == w.ndim
            and x.ndim in (3, 4)
            and x.dtype == w.dtype
            and 1 <= groups <= 65536
            and w.size(0) % groups == 0
            and x.size(1) == w.size(1) * groups
            and all(d == 1 for d in dilation)
            and len(set(stride)) == len(set(padding)) == 1
            and 0 < stride[0] <= 65536
            and 0 <= padding[0] <= 65536
        )
        if one:
            x = self.view(x, x.unsqueeze(2), 15)
            w = self.view(w, w.unsqueeze(2), 15)
        shape = [x.size(0), w.size(0)]
        for i in (2, 3):
            pad = 0 if one and i == 2 else padding[0]
            shape.append((x.size(i) + 2 * pad - w.size(i)) // stride[0] + 1)
        out = self.emit(
            allocate(shape, x),
            33,
            self.node(x),
            self.node(w),
            axis=stride[0],
            offset=padding[0],
            third=int(one),
            mask=groups,
        )
        if bias is not None:
            require(bias.shape == (shape[1],) and bias.dtype == x.dtype)
            b = self.view(bias, bias.view(1, -1, 1, 1), 15)
            out = self.binary("aten.add.Tensor", out, b)
        return self.view(out, out.squeeze(2), 15) if one else out

    def copy(self, x, y, non_blocking=False):
        require(
            type(x) is torch.Tensor
            and x.shape == y.shape
            and x.dtype == y.dtype
            and not non_blocking
            and id(x) not in self.constants
        )
        ptr = self.register(x)
        target = self.bindings[ptr][0]
        require(type(target) is torch.Tensor and target.shape == x.shape)
        aliases = []
        for key, (view, _, base, meta) in self.views.items():
            if base == ptr:
                require(
                    meta == (target.shape, target.stride(), 0),
                    "Only complete identity views can be overwritten",
                )
                aliases.append((key, view, meta))
        require(not any(t is target for _, t, *_ in self.transposed.values()))
        if ptr not in self.latest:
            self.inputs.add(ptr)
        index = super().node(target, 7, self.node(y))
        for key, view, meta in aliases:
            self.views[key] = view, index, ptr, meta
        return x

    def select(self, x, dim, i):
        dim = axis(dim, x.ndim)
        require(-x.size(dim) <= i < x.size(dim) and x.ndim >= 2)
        pos = i % x.size(dim)
        t = self.view(x, x.narrow(dim, pos, 1), 17, dim, pos)
        return self.view(t, t.squeeze(dim), 15)

    def external_selection(self, x, index):
        # Branch guards may only inspect inputs or pure views of the original storage.
        if id(x) in self.views:
            while self.nodes[index].op in (15, 16, 17, 18):
                index = self.nodes[index].left
        return self.nodes[index].op == 0 and id(x) not in self.constants

    def record(self, name, args, kwargs):
        if self._private_views:
            require(
                not any(id(x) in self._private_views for x in args),
                "Branch view escaped",
            )
        if self._branch_depth:
            require(
                not name.split(".")[1].endswith("_"), "Branch mutations are unsupported"
            )
        value = self.constant(name, args, kwargs)
        if value is not None:
            return value
        if name in ("aten.conv1d.default", "aten.conv2d.default"):
            return self.convolution(*args, **kwargs)
        if (
            name == "aten.sub.Tensor"
            and id(args[0]) in self.constants
            and args[0].ndim == 0
        ):
            y = args[1]
            require(y.is_mps and y.is_floating_point() and args[0].dtype == y.dtype)
            x = self.emit(allocate((1,), y), 29, scalar=float(args[0]))
            return self.binary(name, x, y, **kwargs)
        if name in (
            "aten.add.Tensor",
            "aten.mul.Tensor",
            "aten.sub.Tensor",
            "aten.add_.Tensor",
            "aten.mul_.Tensor",
            "aten.sub_.Tensor",
        ):
            return self.binary(name, *args, **kwargs)
        if name in (
            "aten.rand_like.default",
            "aten.randn_like.default",
            "aten.rand.default",
            "aten.randn.default",
        ):
            like = "_like." in name
            x = args[0]
            dtype = kwargs.get("dtype", x.dtype if like else torch.get_default_dtype())
            device = kwargs.get("device", x.device if like else None)
            require(
                len(args) == 1
                and str(device) in ("mps", "mps:0")
                and dtype in self.random_dtypes
                and kwargs.get("layout", torch.strided) == torch.strided
                and not kwargs.get("pin_memory", False)
                and kwargs.get("memory_format", torch.contiguous_format)
                == torch.contiguous_format
            )
            shape = x.shape if like else x
            require(
                1 <= len(shape) <= 4 and min(shape) > 0 and math.prod(shape) < 2**27
            )
            self.random = True
            result = torch.empty(shape, device=device, dtype=dtype)
            return self.emit(result, 31 if name.startswith("aten.randn") else 30)
        x = args[0] if args else None
        if name == "aten.sum.default":
            require(x.dtype == torch.bool and x.numel() <= 2**24 and not kwargs)
            idx = self.node(x)
            count = self.emit(allocate((), x, torch.int64), 39, idx)
            if self.external_selection(x, idx):
                self.predicates[self.node(count)] = (x, 1)
            return count
        if name in ("aten.__and__.Tensor", "aten.bitwise_and.Tensor"):
            y = args[1]
            require(x.dtype == y.dtype == torch.bool)
            return self.emit(
                allocate(torch.broadcast_shapes(x.shape, y.shape), x),
                38,
                self.node(x),
                self.node(y),
            )
        if name == "aten.any.default":
            require(x.dtype == torch.bool and not kwargs)
            return self.emit(allocate((), x), 42, self.node(x))
        comparisons = (
            "aten.lt.Scalar",
            "aten.le.Scalar",
            "aten.gt.Scalar",
            "aten.ge.Scalar",
        )
        if name in comparisons:
            val = args[1]
            require(
                not kwargs
                and x.is_floating_point()
                and type(val) in (int, float)
                and math.isfinite(val)
                and C.c_float(val).value == val
                and abs(val) <= torch.finfo(x.dtype).max,
                "Expected a finite FP32 threshold in range",
            )
            return self.emit(
                allocate(x.shape, x, torch.bool),
                43 + comparisons.index(name),
                self.node(x),
                scalar=val,
            )
        if name == "aten.eq.Scalar":
            val = args[1]
            if x.dtype == torch.int64:
                idx = self.node(x)
                require(
                    idx in self.predicates
                    and self.nodes[idx].op == 39
                    and type(val) is int
                    and val == self.predicates[idx][0].numel()
                )
                result = self.emit(allocate((), x, torch.bool), 36, idx, scalar=val)
                self.predicates[self.node(result)] = self.predicates[idx]
                return result
            require(
                type(val) in (int, float, bool)
                and val in (0, 1)
                and (x.is_floating_point() or x.dtype == torch.bool)
            )
            idx = self.node(x)
            result = self.emit(allocate(x.shape, x, torch.bool), 36, idx, scalar=val)
            if self.external_selection(x, idx):
                self.predicates[self.node(result)] = (x, val)
            return result
        if name == "aten.all.default":
            require(x.dtype == torch.bool and not kwargs)
            idx = self.node(x)
            result = self.emit(allocate((), x), 37, idx)
            if idx in self.predicates:
                self.predicates[self.node(result)] = self.predicates[idx]
            elif self.external_selection(x, idx):
                self.predicates[self.node(result)] = (x, 1)
            return result
        if name == "aten.is_nonzero.default":
            require(not self._branch_depth, "Host guards inside device branches are unsupported")
            idx = self.node(x)
            require(
                self.nodes[idx].op in (36, 37)
                and idx in self.predicates
                and x.numel() == 1,
                "Only all-equal input guards can drive captured branches",
            )
            source, val = self.predicates[idx]
            flag = bool((source == val).all())
            self.guards.append((source, val, flag))
            return flag
        if name == "aten.clone.default":
            require(not kwargs and (x.is_contiguous() or id(x) in self.constants))
            return self.emit(allocate(x.shape, x), 7, self.node(x))
        if name == "aten.copy_.default":
            return self.copy(*args, **kwargs)
        if name == "aten.contiguous.default":
            require(not kwargs or kwargs == {"memory_format": torch.contiguous_format})
            if x.is_contiguous():
                return x
            return self.emit(allocate(x.shape, x), 7, self.node(x))
        if name == "aten.select.int":
            return self.select(*args)
        if name == "aten.unbind.int":
            dim = axis(args[1] if len(args) > 1 else 0, x.ndim)
            require(x.size(dim) <= 128)
            return tuple(self.select(x, dim, i) for i in range(x.size(dim)))
        if name == "aten.flatten.using_ints":
            return self.view(x, x.flatten(*args[1:]), 15)
        if name == "aten.permute.default":
            require(len(args[1]) == x.ndim)
            order = list(range(x.ndim))
            for i, target in enumerate(args[1]):
                j = order.index(axis(target, x.ndim))
                require(j >= i)
                if i != j:
                    x = self.view(x, x.transpose(i, j), 16, i, j)
                    order[i], order[j] = order[j], order[i]
            return x
        if name == "aten.index.Tensor":
            if x.ndim == 2 and len(args[1]) == 2:
                # Mask factories express a reshape as an identity Cartesian gather.
                row, col = args[1]
                require(
                    all(
                        id(t) in self.constants and t.dtype == torch.int64
                        for t in (row, col)
                    )
                )
                shape = torch.broadcast_shapes(row.shape, col.shape)
                require(len(shape) <= 5 and math.prod(shape) == x.numel() <= 2**24)
                flat = row.expand(shape) * x.size(1) + col.expand(shape)
                require(
                    torch.equal(
                        flat.flatten(), torch.arange(x.numel(), device=flat.device)
                    )
                    and bool(((col >= 0) & (col < x.size(1))).all())
                )
                return self.emit(allocate(shape, x), 15, self.node(x))
            require(
                x.ndim == 2
                and len(args[1]) == 1
                and isinstance(args[1][0], torch.Tensor)
            )
            return self.record("aten.embedding.default", (x, args[1][0]), {})
        if name == "aten.masked_fill.Scalar":
            _, mask, val = args
            require(
                mask.dtype == torch.bool
                and x.is_floating_point()
                and not math.isnan(val)
            )
            return self.emit(
                allocate(torch.broadcast_shapes(x.shape, mask.shape), x),
                35,
                self.node(x),
                self.node(mask),
                scalar=val,
            )
        if name == "aten.embedding.default":
            require(
                len(args) in (2, 3)
                and not kwargs
                and x.ndim == 2
                and x.is_floating_point()
            )
            ids = args[1]
            return self.emit(
                allocate((*ids.shape, x.size(1)), x),
                26,
                self.node(x),
                self.indices(ids, x.size(0)),
            )
        if name == "aten.index_copy_.default":
            _, dim, ids, values = args
            dim = axis(dim, x.ndim)
            require(
                type(x) is torch.Tensor
                and x.is_floating_point()
                and ids.shape == (1,)
                and values.shape == (*x.shape[:dim], 1, *x.shape[dim + 1 :])
                and x.dtype == values.dtype
                and id(x) not in self.views
            )
            return self.emit(
                x,
                27,
                self.node(x),
                self.node(values),
                third=self.indices(ids, x.size(dim)),
                axis=dim,
            )
        if name == "aten.dropout.default" and len(args) == 3 and not args[2]:
            return x
        if name in ("aten.to.dtype", "aten.to.dtype_layout", "aten.to.device"):
            dest, dtype = x.device, x.dtype
            if name == "aten.to.dtype":
                require(len(args) == 2 and not kwargs)
                dtype = args[1]
            elif name == "aten.to.device":
                require(len(args) == 3 and not kwargs)
                dest, dtype = args[1:]
            else:
                require(
                    set(kwargs) <= {"device", "dtype", "layout"}
                    and kwargs.get("layout", torch.strided) == torch.strided
                )
                dest, dtype = kwargs.get("device", dest), kwargs.get("dtype", dtype)
            require(str(dest) in ("mps", "mps:0"))
            if x.dtype == dtype:
                return x
            require(dtype in (torch.float32, torch.float16, torch.bfloat16, torch.bool))
            return self.emit(allocate(x.shape, x, dtype), 19, self.node(x))
        if name == "aten.detach.default":
            v = x.detach()
            self.views[id(v)] = (
                v,
                self.node(x),
                self.register(x),
                (v.shape, v.stride(), v.storage_offset()),
            )
            self.aliased.add(self.register(x))
            return v
        if name == "aten.alias.default":
            return self.view(x, torch.ops.aten.alias.default(x), 15)
        if name in ("aten.view.default", "aten.reshape.default"):
            try:
                v = x.view(args[1])
            except RuntimeError:
                if name != "aten.reshape.default":
                    raise
                shape = torch.empty(x.shape, device="meta").reshape(args[1]).shape
                return self.emit(allocate(shape, x), 15, self.node(x))
            return self.view(x, v, 15)
        if name == "aten.unsqueeze.default":
            return self.view(x, x.unsqueeze(args[1]), 15)
        if name == "aten.transpose.int":
            return self.view(
                x,
                x.transpose(*args[1:]),
                16,
                axis(args[1], x.ndim),
                axis(args[2], x.ndim),
            )
        if name == "aten.expand.default":
            return self.view(x, x.expand(args[1]), 18)
        if name == "aten.slice.Tensor":
            dim, start, end, step = [*args[1:], *[0, None, None, 1][len(args) - 1 :]]
            dim = axis(dim, x.ndim)
            require(step == 1)
            start, end, _ = slice(start, end).indices(x.size(dim))
            return self.view(x, x.narrow(dim, start, end - start), 17, dim, start)
        if name in ("aten.split.Tensor", "aten.split_with_sizes.default"):
            dim = axis(args[2] if len(args) == 3 else 0, x.ndim)
            sizes = args[1]
            if type(sizes) is int:
                require(sizes > 0 and x.size(dim) <= 128 * sizes)
                sizes = [
                    min(sizes, x.size(dim) - i) for i in range(0, x.size(dim), sizes)
                ]
            require(
                0 < len(sizes) <= 128 and min(sizes) > 0 and sum(sizes) == x.size(dim)
            )
            out, start = [], 0
            for size in sizes:
                out.append(self.view(x, x.narrow(dim, start, size), 17, dim, start))
                start += size
            return tuple(out)
        if name == "aten.chunk.default":
            dim = axis(args[2] if len(args) == 3 else 0, x.ndim)
            require(0 < args[1] <= 128)
            chunks = x.chunk(args[1], dim)
            return tuple(
                self.view(x, v, 17, dim, i * chunks[0].size(dim))
                for i, v in enumerate(chunks)
            )
        if name == "aten.cat.default":
            require(len(x) == 2 and x[0].dtype == x[1].dtype and x[0].ndim == x[1].ndim)
            left, right = x
            dim = axis(args[1] if len(args) == 2 else 0, left.ndim)
            shape = list(left.shape)
            require(
                all(
                    a == b
                    for i, (a, b) in enumerate(zip(left.shape, right.shape))
                    if i != dim
                )
            )
            shape[dim] += right.size(dim)
            return self.emit(
                allocate(shape, left), 20, self.node(left), self.node(right), axis=dim
            )
        if name == "aten.matmul.default":
            y = args[1]
            require(
                x.is_floating_point()
                and x.ndim == y.ndim == 3
                and x.shape[:1] == y.shape[:1]
                and x.shape[-1] == y.shape[-2]
                and x.dtype == y.dtype
            )
            return self.emit(
                allocate((*x.shape[:-1], y.size(-1)), x), 4, self.node(x), self.node(y)
            )
        if name in (
            "aten.mean.dim",
            "aten.pow.Tensor_Scalar",
            "aten.square.default",
            "aten.layer_norm.default",
        ):
            require(x.is_floating_point())
        if (name == "aten.pow.Tensor_Scalar" and args[1] == 2) or (name == "aten.square.default" and len(args)==1 and not kwargs):
            return self.emit(allocate(x.shape, x), 32, self.node(x))
        if name == "aten.mean.dim":
            require(len(args) == 3 and args[2] and len(args[1]) == 1 and not kwargs)
            dim = axis(args[1][0], x.ndim)
            shape = list(x.shape)
            shape[dim] = 1
            return self.emit(allocate(shape, x), 25, self.node(x), axis=dim)
        if name == "aten.layer_norm.default":
            require(
                2 <= len(args) <= 6 and not kwargs and list(args[1]) == [x.size(-1)]
            )
            w, b = (args[2:4] + (None, None))[:2]
            eps = args[4] if len(args) > 4 else 1.0e-5
            require(
                1e-12 <= eps <= 1
                and all(
                    t is None or (t.shape == (x.size(-1),) and x.dtype == t.dtype)
                    for t in (w, b)
                )
            )
            return self.emit(
                allocate(x.shape, x),
                28,
                self.node(x),
                self.node(w) if w is not None else -1,
                third=self.node(b) if b is not None else -1,
                scalar=eps,
            )
        unary = {
            "aten.cos.default": 21,
            "aten.sin.default": 22,
            "aten.neg.default": 23,
            "aten.rsqrt.default": 24,
            "aten.tanh.default": 34,
        }
        if name in unary:
            require(x.is_floating_point())
            return self.emit(allocate(x.shape, x), unary[name], self.node(x))
        if name not in ("aten.copy_.default", "aten.t.default") and isinstance(
            x, torch.Tensor
        ):
            require(
                x.is_floating_point(), f"Unsupported nonfloating graph operation {name}"
            )
        return super().record(name, args, kwargs)
