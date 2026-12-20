"""Fixed ATen graph replay on MPS, preserving PyTorch's operator boundaries."""

import torch
from .graph import _dense
from .graph_ops import InferenceCapture, allocate, require
from .runtime import Unsupported


_INDEX_PAIRS = {
    "aten.topk.default",
    "aten.sort.default",
    "aten.sort.stable",
    "aten.max.dim",
    "aten.min.dim",
    "aten.cummax.default",
    "aten.cummin.default",
}
_PAIRS = _INDEX_PAIRS | {
    "aten.var_mean.correction",
    "aten.std_mean.correction",
    "aten.aminmax.default",
}


class OperatorCapture(InferenceCapture):
    """Use the same placement, state, view and index checks as MPSGraph capture."""

    random_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def __init__(self):
        super().__init__()
        require(
            hasattr(torch._C, "_create_function_from_graph")
            and hasattr(torch._C, "Graph"),
            "This PyTorch build lacks the ATen graph executor",
        )
        self.ir = torch._C.Graph()
        self.args = []
        self.generator_slot = None
        self.explicit_generators = []
        self.values = {}
        self.external = set()
        self.ranges = {}
        self.gather_sources = {}

    def value(self, x):
        if isinstance(x, torch.Tensor):
            if id(x) in self.values:
                return self.values[id(x)][1]
            if id(x) in self.constants:
                # Keep a snapshot of each range-derived tensor. No host arithmetic
                # or mutable Python closure is needed when the executable runs.
                if x.is_cpu:
                    require(x.ndim == 0)
                return self.ir.insertConstant(x.clone())
            require(x.is_mps, "ATen replay requires MPS inputs")
            self.args.append(x)
            self.external.add(self.register(x))
            val = self.ir.addInput()
            self.values[id(x)] = x, val
            return val
        if isinstance(x, (list, tuple)) and any(isinstance(t, torch.Tensor) for t in x):
            require(all(isinstance(t, torch.Tensor) for t in x))
            result = self.ir.insertNode(
                self.ir.create("prim::ListConstruct", [self.value(t) for t in x])
            ).output()
            return result.setType(torch._C.ListType.ofTensors())
        return self.ir.insertConstant(list(x) if isinstance(x, tuple) else x)

    def indices(self, ids, limit):
        # Position IDs derived from a boolean prefix sum can be proven in range
        # for every replay. Never trust the values of capture-time placeholders.
        if id(ids) in self.ranges:
            lo, hi = self.ranges[id(ids)]
            require(
                0 <= lo <= hi < limit and ids.dtype in (torch.int32, torch.int64),
                "Could not prove index bounds",
            )
            return self.node(ids)
        if id(ids) in self.gather_sources:
            # Checking the entire source table also covers changing gather indices.
            super().indices(self.gather_sources[id(ids)], limit)
            return self.node(ids)
        return super().indices(ids, limit)

    def view(self, x, v, op, dim=0, offset=0):
        v = super().view(x, v, op, dim, offset)
        if id(x) in self.gather_sources:
            self.gather_sources[id(v)] = self.gather_sources[id(x)]
        if id(x) in self.ranges:
            self.ranges[id(v)] = self.ranges[id(x)]
        return v

    def copy(self, x, y, non_blocking=False):
        result = super().copy(x, y, non_blocking)
        # copy_ can replace the contents through any complete identity view.
        # Neither the owner nor its aliases retain the original index proof.
        ptr = self.register(x)
        owner = self.bindings[ptr][0]
        self.ranges.pop(id(owner), None)
        self.gather_sources.pop(id(owner), None)
        for key, (_, _, base, _) in self.views.items():
            if base == ptr:
                self.ranges.pop(key, None)
                self.gather_sources.pop(key, None)
        return result

    def interval(self, name, args, out):
        if not isinstance(out, torch.Tensor):
            return
        if out.dtype == torch.bool:
            self.ranges[id(out)] = (0, 1)
            return
        if (
            out.dtype not in (torch.int32, torch.int64)
            or id(args[0]) not in self.ranges
        ):
            return
        a, b = self.ranges[id(args[0])]
        if name == "aten.cumsum.default":
            size = out.size(args[1])
            a, b = min(a, 0) * size, max(b, 0) * size
        elif name in ("aten.add.Tensor", "aten.mul.Tensor"):
            y = args[1]
            if type(y) is int:
                c, d = y, y
            elif id(y) in self.ranges:
                c, d = self.ranges[id(y)]
            else:
                return
            if name == "aten.add.Tensor":
                a, b = a + c, b + d
            else:
                edges = (a * c, a * d, b * c, b * d)
                a, b = min(edges), max(edges)
        elif name not in (
            "aten.to.dtype",
            "aten.type_as.default",
            "aten.to.dtype_layout",
        ):
            return
        info = torch.iinfo(out.dtype)
        if info.min <= a <= b <= info.max:
            self.ranges[id(out)] = a, b

    def infer(self, func, args, kwargs):
        # Reuse ATen's Meta implementation for fixed-output, nonaliasing operators.
        schema = func._schema
        tags = func.tags
        require(
            schema.name.startswith("aten::")
            and not schema.is_mutable
            and len(schema.returns) == (2 if str(func) in _PAIRS else 1)
            and all(r.alias_info is None for r in schema.returns)
            and not any(
                t in tags
                for t in (
                    torch.Tag.dynamic_output_shape,
                    torch.Tag.data_dependent_output,
                    torch.Tag.nondeterministic_seeded,
                )
            )
            and "device" not in kwargs
            and "out" not in kwargs
        )

        def meta(x):
            if isinstance(x, torch.Tensor):
                self.node(x)
                return torch.empty_strided(
                    x.shape, x.stride(), dtype=x.dtype, device="meta"
                )
            return x

        result = func(
            *torch.utils._pytree.tree_map(meta, args),
            **torch.utils._pytree.tree_map(meta, kwargs),
        )

        def buffer(result):
            require(
                isinstance(result, torch.Tensor) and result.is_meta and _dense(result),
                f"Unsupported output layout for {func}",
            )
            y = allocate(result.shape, args[0], result.dtype)
            if not result.is_contiguous():
                y = torch.empty_strided(
                    result.shape, result.stride(), device=y.device, dtype=y.dtype
                )
                self.dense_outputs.add(id(y))
            return self.emit(y, 100)

        name = str(func)
        if name not in _PAIRS:
            return buffer(result)
        require(isinstance(result, tuple) and len(result) == 2)
        pair = tuple(buffer(t) for t in result)
        if name in _INDEX_PAIRS:
            # Even a top-1 result may point at the final element of the source.
            dim = next(
                (args[i] if i < len(args) else kwargs.get("dim", arg.default_value))
                for i, arg in enumerate(schema.arguments)
                if arg.name == "dim"
            )
            self.ranges[id(pair[1])] = (0, args[0].size(dim) - 1)
        return pair

    def draw(self, name, args, kwargs):
        # Pass the optional generator as a live argument. Never swap global
        # RNG states or consume random numbers while validating a capture.
        if "_like." in name:
            require(args[0].is_mps and args[0].is_contiguous())
            self.node(args[0])
        opts = dict(kwargs)
        supplied = opts.pop("generator", None)
        out = self.record(name.replace(".generator", ".default"), args, opts)
        kind = "aten::randn" if name.startswith("aten.randn") else "aten::rand"
        if supplied is not None:
            require(
                isinstance(supplied, torch.Generator) and supplied.device.type == "mps",
                "Expected a live MPS generator",
            )
            # Dispatcher may wrap the same generator in distinct Python objects.
            # Pass each handle through unchanged so shared draws stay ordered.
            self.args.append(supplied)
            self.explicit_generators.append(supplied)
            typ = torch._C._jit_try_infer_type(supplied).type()
            generator = self.ir.addInput().setType(torch._C.OptionalType(typ))
        else:
            if self.generator_slot is None:
                self.generator_slot = len(self.args)
                self.args.append(None)
                typ = torch._C._jit_try_infer_type(torch.Generator(device="mps")).type()
                self.generator = self.ir.addInput().setType(torch._C.OptionalType(typ))
            generator = self.generator
        values = [
            self.value(list(out.shape)),
            generator,
            self.value(out.dtype),
            self.value(None),
            self.value(out.device),
            self.value(False),
        ]
        node = self.ir.insertNode(self.ir.create(kind, values))
        require(".generator(" in node.schema(), "Unable to bind MPS generator")
        self.values[id(out)] = out, node.output()
        return out

    def seed(self, seed):
        if self.generator_slot is not None:
            self.args[self.generator_slot] = torch.Generator(device="mps").manual_seed(
                seed
            )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        try:
            name = str(func)
            if name in ("aten.dropout.default", "aten.dropout_.default"):
                # Evaluation dropout is an identity, including storage aliases.
                require(
                    len(args) == 3
                    and not kwargs
                    and args[2] is False
                    and type(args[1]) in (float, int)
                    and 0 <= args[1] <= 1,
                    "Training dropout cannot be replayed as an identity",
                )
                return args[0]
            if func._schema.is_mutable and args:
                self.ranges.pop(id(args[0]), None)
                self.gather_sources.pop(id(args[0]), None)
            if name in (
                "aten.rand.default",
                "aten.randn.default",
                "aten.rand_like.default",
                "aten.randn_like.default",
                "aten.rand.generator",
                "aten.randn.generator",
                "aten.rand_like.generator",
                "aten.randn_like.generator",
            ):
                return self.draw(name, args, kwargs or {})
            known = (
                # Fixed-output reductions. infer() checks Meta shape, dtype,
                # aliasing and storage bounds before emitting the ATen call.
                "aten.matmul.default",
                "aten.mm.default",
                "aten.bmm.default",
                "aten.mv.default",
                "aten.addmm.default",
                "aten.addmv.default",
                "aten.baddbmm.default",
                "aten.outer.default",
                "aten.dot.default",
                "aten.sum.dim_IntList",
                "aten.mean.dim",
                "aten.prod.dim_int",
                "aten.linalg_vector_norm.default",
                "aten.logsumexp.default",
                "aten.std.correction",
                "aten.var.correction",
                "aten._log_softmax.default",
                "aten.log_softmax.int",
                "aten.cumsum.default",
                "aten.flip.default",
                "aten.roll.default",
                "aten.pixel_shuffle.default",
                "aten.pixel_unshuffle.default",
                "aten.adaptive_avg_pool2d.default",
                "aten.avg_pool2d.default",
                "aten.max_pool2d.default",
                "aten.upsample_nearest2d.vec",
                "aten.pow.Tensor_Scalar",
                "aten.upsample_bicubic2d.vec",
                "aten.upsample_bilinear2d.vec",
                "aten._softmax.default",
                "aten.softmax.int",
                "aten.amax.default",
                "aten.amin.default",
            )
            if (
                args
                and type(args[0]) is torch.Tensor
                and id(args[0]) not in self.constants
                and (
                    name in known
                    or name in _PAIRS
                    or (
                        name
                        in {"aten.mul.Tensor", "aten.add.Tensor", "aten.sub.Tensor"}
                        and isinstance(args[1], torch.Tensor)
                        and args[0].dtype != args[1].dtype
                    )
                    or (
                        torch.Tag.pointwise in func.tags
                        and not func._schema.is_mutable
                        and name.split(".")[1]
                        not in (
                            "add",
                            "mul",
                            "sub",
                            "eq",
                            "bitwise_and",
                            "__and__",
                            "pow",
                        )
                    )
                )
            ):
                out = self.infer(func, args, kwargs or {})
            elif name == "aten.batch_norm.default":
                # Training mutates running statistics even though the schema
                # has no writable alias annotations.
                require(
                    len(args) == 9
                    and not kwargs
                    and args[5] is False
                    and all(isinstance(t, torch.Tensor) for t in args[3:5]),
                    "Expected evaluation batch normalization with fixed statistics",
                )
                out = self.infer(func, args, {})
            elif (
                name
                in (
                    "aten.relu_.default",
                    "aten.silu_.default",
                    "aten.hardtanh_.default",
                    "aten.hardswish_.default",
                )
                and not kwargs
            ):
                # A captured scratch buffer can be updated in place. External
                # inputs and views must never be written through this route.
                x = args[0]
                require(
                    id(x) in self.values
                    and id(x) not in self.views
                    and self.register(x) not in self.external
                    and x.is_floating_point(),
                    "Expected a private activation",
                )
                out = self.emit(x, 100, self.node(x))
            elif name == "aten.gather.default" and not kwargs:
                table, dim, ids = args
                require(ids.dtype == torch.int64)
                self.indices(ids, table.size(dim))
                out = self.infer(func, args, {})
                self.gather_sources[id(out)] = self.bindings[self.register(table)][0]
            elif name == "aten.type_as.default" and id(args[0]) not in self.constants:
                self.node(args[0])
                self.node(args[1])
                require(args[1].is_mps)
                out = self.emit(allocate(args[0].shape, args[0], args[1].dtype), 100)
            elif (
                name == "aten.to.dtype"
                and args[1] in (torch.int32, torch.int64)
                and id(args[0]) not in self.constants
            ):
                self.node(args[0])
                out = self.emit(allocate(args[0].shape, args[0], args[1]), 100)
            else:
                out = self.record(name, args, kwargs or {})
            if (kwargs or {}).get("alpha", 1) == 1:
                self.interval(name, args, out)
            if isinstance(out, bool) or id(out) in self.constants:
                return out
            schema = func._schema
            values = []
            for i, arg in enumerate(schema.arguments):
                obj = (
                    args[i]
                    if i < len(args)
                    else (kwargs or {}).get(arg.name, arg.default_value)
                )
                if isinstance(obj, (tuple, list)) and not obj:
                    # TorchScript cannot infer a type for e.g. the default
                    # pooling stride []. Recover it from the ATen schema.
                    require(isinstance(arg.type, torch._C.ListType))
                    empty = self.ir.insertNode(
                        self.ir.create("prim::ListConstruct", [])
                    )
                    values.append(empty.output().setType(arg.type))
                else:
                    values.append(self.value(obj))
            node = self.ir.insertNode(
                self.ir.create(schema.name, values, len(schema.returns))
            )
            require(node.schema() != "(no schema)", f"Could not bind {name} to ATen")
            if name in _PAIRS:
                for t, v in zip(out, node.outputs(), strict=True):
                    self.values[id(t)] = t, v
            elif isinstance(out, (tuple, list)):
                node.output().setType(torch._C.ListType.ofTensors())
                unpack = self.ir.insertNode(
                    self.ir.create("prim::ListUnpack", [node.output()], len(out))
                )
                for t, v in zip(out, unpack.outputs()):
                    self.values[id(t)] = t, v
            else:
                self.values[id(out)] = out, node.output()
            return out
        except BaseException:
            self.failed = True
            raise

    def finish(self):
        if self.outputs is None:
            self.outputs = {
                p for p in self.written if id(self.bindings[p][0]) in self.values
            }
        self.inputs.update(self.external)
        super().finish()
        destinations = [
            self.bindings[p][0] for p in self.written if p not in self.external
        ]
        results = [self.values[id(t)][1] for t in destinations]
        packed = self.ir.insertNode(
            self.ir.create("prim::TupleConstruct", results)
        ).output()
        packed.setType(torch._C.TupleType([x.type() for x in results]))
        self.ir.registerOutput(packed)
        self.ir.lint()
        # The executor handles calls natively. Keep the Python model, callbacks
        # and capture-time temporary tensors out of the replay path.
        self.destinations = destinations
        self.executable = torch._C._create_function_from_graph(
            "metalport_step", self.ir
        )
        self.values.clear()
        self.ranges.clear()
        self.gather_sources.clear()

    def run(self):
        if not self.random:
            return self._execute()
        generators = list(self.explicit_generators)
        outside = None
        if self.generator_slot is not None:
            private = self.args[self.generator_slot]
            if private is None:
                outside = torch.mps.get_rng_state()
            else:
                generators.append(private)
        states = [(g, g.get_state()) for g in generators]
        try:
            return self._execute()
        except BaseException:
            if outside is not None:
                torch.mps.set_rng_state(outside)
            for g, state in states:
                g.set_state(state)
            raise

    def _execute(self, *, synchronize=True):
        # The optimizing executor can rewrite addmm into mm + add, rounding
        # twice in FP16/BF16. Keep the original operator order on every call.
        with torch.jit.optimized_execution(False):
            outputs = self.executable(*self.args)
        for dst, src in zip(self.destinations, outputs, strict=True):
            if (
                dst.shape != src.shape
                or dst.dtype != src.dtype
                or dst.device != src.device
            ):
                raise Unsupported("ATen replay result metadata changed")
            dst.copy_(src)
        if synchronize:
            torch.mps.synchronize()
