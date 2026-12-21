"""Shape-polymorphic inference using torch.export and optional Metal fusion."""

from contextlib import contextmanager, nullcontext
from threading import RLock
import inspect
import operator
from threading import get_ident

import torch
from .runtime import Unsupported
from .graph_state import ReplayState
from .graph_transaction import current
from .graph_ops import require


_export_lock = RLock()
_rng_lock = RLock()


@contextmanager
def _trace_attributes(module):
    # Some rotary implementations assign symbolic lengths and FakeTensors
    # to plain attributes during export. Do not leak those into eager calls.
    from torch._subclasses.fake_tensor import FakeTensor

    old = [(m, vars(m).copy()) for m in module.modules()]
    try:
        yield
    finally:
        for m, previous in old:
            for key, value in list(vars(m).items()):
                if isinstance(
                    value, (FakeTensor, torch.SymInt, torch.SymBool, torch.SymFloat)
                ):
                    if key in previous:
                        vars(m)[key] = previous[key]
                    else:
                        del vars(m)[key]


@contextmanager
def _symbolic_layouts():
    # FX's optional tensor_meta memory-format hint can accidentally constrain
    # a dynamic cache slice to exclude the full allocation. Leave strides and
    # all executable graph guards intact. Only change hints on this thread.
    from torch.fx.experimental import proxy_tensor
    from unittest.mock import patch

    original = getattr(proxy_tensor, "_extract_tensor_metadata", None)
    if (
        original is None
        or "include_contiguity" not in inspect.signature(original).parameters
    ):
        yield
        return
    owner = get_ident()

    def metadata(value, *args, **kwargs):
        if owner == get_ident() and not args and not kwargs:
            return original(value, include_contiguity=False)
        return original(value, *args, **kwargs)

    with patch.object(proxy_tensor, "_extract_tensor_metadata", metadata):
        yield


@torch.library.custom_op("metalport::state_copy", mutates_args={"dst"})
def _state_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.copy_(src)


@_state_copy.register_fake
def _state_meta(dst, src):
    # Prevent Meta's overlap heuristic from specializing a strided slice.
    # Replay still invokes ATen copy_ with its actual overlap checks.
    require(dst.shape == src.shape and dst.dtype == src.dtype)


@torch.library.custom_op("metalport::symbolic_conv2d", mutates_args=())
def _conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    groups: int,
) -> torch.Tensor:
    return torch.conv2d(x, weight, bias, stride, padding, dilation, groups)


@_conv2d.register_fake
def _conv2d_meta(x, weight, bias, stride, padding, dilation, groups):
    # On 2.14 the fake MPS layout query can specialize a symbolic batch.
    # Ask the same convolution about its output layout on a fixed-size fake
    # batch, then restore the symbolic extent. No data is copied or padded.
    sample = x.new_empty_strided((2, *x.shape[1:]), x.stride())
    out = torch.conv2d(sample, weight, bias, stride, padding, dilation, groups)
    return x.new_empty_strided(
        (x.shape[0], *out.shape[1:]), out.stride(), dtype=out.dtype
    )


def _batch_conv(x, weight, bias, stride, padding, dilation, groups):
    return (
        x.ndim == weight.ndim == 4
        and x.device.type == "mps"
        and isinstance(x.shape[0], torch.SymInt)
        and all(type(s) is int for s in (*x.shape[1:], *x.stride(), *weight.shape))
        and type(groups) is int
        and all(
            type(pair) is tuple and len(pair) == 2 and all(type(v) is int for v in pair)
            for pair in (stride, padding, dilation)
        )
        and x.is_contiguous(memory_format=torch.channels_last)
    )


class _StateMode(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.conv2d
            and torch.__version__.startswith("2.14.")
            and len(args) == 7
            and not kwargs
            and _batch_conv(*args)
        ):
            x, weight, bias, stride, padding, dilation, groups = args
            return _conv2d(
                x, weight, bias, list(stride), list(padding), list(dilation), groups
            )
        if func is torch.Tensor.copy_ and len(args) == 2 and not kwargs:
            dst, src = args
            if (
                isinstance(src, torch.Tensor)
                and dst.shape == src.shape
                and dst.dtype == src.dtype
            ):
                _state_copy(dst, src)
                return dst
        return func(*args, **(kwargs or {}))


def _export(module, args, shapes, fuse, stateful=False):
    # 2.9 can reuse an untracked symbolic stride when tracing indexed vmaps.
    # Keep its fake-tensor cache change local to export, including on failure.
    from torch._dynamo import config

    with _export_lock:
        cache = (
            config.patch(fake_tensor_cache_enabled=False)
            if torch.__version__.startswith("2.9.")
            else nullcontext()
        )
        from ._compiler_state import export_attention

        from .compiler.attention_layout import ExportRouting

        if fuse:
            from .compiler import flash_export  # noqa: F401

        token = export_attention.set(fuse)
        try:
            with (
                cache,
                _trace_attributes(module),
                _symbolic_layouts() if stateful else nullcontext(),
                ExportRouting(fuse),
                _StateMode() if stateful else nullcontext(),
            ):
                return torch.export.export(
                    module, args, dynamic_shapes=shapes, strict=False
                )
        finally:
            export_attention.reset(token)


def _dim(dim):
    name = getattr(dim, "__name__", None)
    require(
        isinstance(name, str)
        and not hasattr(dim, "root")
        and type(dim.min) is int
        and type(dim.max) is int
        and 0 <= dim.min <= dim.max < 2**31,
        "Use named Dim objects with a finite maximum",
    )
    return (name, max(1, dim.min), dim.max)


def _overlap(a, b):
    # validate() has already required contiguous, positive-size inputs.
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return False
    start_a = a.storage_offset() * a.element_size()
    start_b = b.storage_offset() * b.element_size()
    return start_a < start_b + b.nbytes and start_b < start_a + a.nbytes


def _identities(args):
    seen = {}
    return tuple(seen.setdefault(id(x), i) for i, x in enumerate(args))


# Elementwise, shape-preserving updates of explicitly mutable state.
# Both replay modes validate ownership. Journal mode snapshots the
# destination view before the write, including non-contiguous slices.
_FLOAT_UPDATES = {
    "aten.sin_.default",
    "aten.cos_.default",
    "aten.atan_.default",
    "aten.asinh_.default",
    "aten.sinh_.default",
    "aten.expm1_.default",
    "aten.log1p_.default",
    "aten.erf_.default",
    "aten.floor_.default",
    "aten.ceil_.default",
    "aten.round_.default",
    "aten.trunc_.default",
    "aten.frac_.default",
    "aten.sign_.default",
    "aten.reciprocal_.default",
    "aten.square_.default",
    "aten.log_.default",
    "aten.exp_.default",
    "aten.pow_.Scalar",
    "aten.neg_.default",
    "aten.abs_.default",
    "aten.rsqrt_.default",
    "aten.sqrt_.default",
    "aten.tanh_.default",
    "aten.sigmoid_.default",
    "aten.relu_.default",
    "aten.clamp_max_.default",
    "aten.clamp_min_.default",
    "aten.clamp_.default",
    "aten.lerp_.Tensor",
    "aten.addcdiv_.default",
    "aten.addcmul_.default",
    "aten.div_.Tensor",
    "aten.sub_.Tensor",
}

_STATE_WRITES = {
    "aten.masked_scatter_.default",
    "aten.put_.default",
    "aten.index_reduce_.default",
    "aten.scatter_reduce_.two",
    "aten.scatter_.value",
    "aten.index_fill_.int_Scalar",
    "aten.index_fill_.int_Tensor",
    "aten.masked_fill_.Tensor",
    "aten.copy_.default",
    "aten.zero_.default",
    "aten.fill_.Scalar",
    "aten.masked_fill_.Scalar",
    "aten.add_.Tensor",
    "aten.mul_.Tensor",
    "aten.lerp_.Scalar",
    "aten.index_copy_.default",
    "aten.index_add_.default",
    "aten.index_put_.default",
    "aten.scatter_.src",
    "aten.scatter_add_.default",
}


def _state_update(node, target):
    op = str(node.target)
    if op in _STATE_WRITES:
        return True
    value = target.meta.get("val")
    return (
        op in _FLOAT_UPDATES
        and isinstance(value, torch.Tensor)
        and value.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def _check_graph(graph, mutable_inputs=()):
    """Permit scratch updates and selected writes to isolated state inputs."""
    state = set()
    writes = set()
    aliases = set()
    indices = {}
    inputs = []
    for node in graph.nodes:
        if node.op == "placeholder":
            if len(inputs) in mutable_inputs:
                state.add(node)
            inputs.append(node)
        if node.op in ("placeholder", "get_attr"):
            aliases.add(node)
        elif node.op == "call_function":
            schema = getattr(node.target, "_schema", None)
            if schema is None:
                # A zero-trip loop may return a carried tensor unchanged.
                # Never treat a conditional result as owned scratch storage.
                if isinstance(node.target, torch._ops.HigherOrderOperator):
                    aliases.add(node)
                if node.target == operator.getitem and node.args[0] in aliases:
                    aliases.add(node)
                    if node.args[0] in state:
                        state.add(node)
                continue
            require(
                schema.name.startswith("aten::")
                or schema.name
                in ("metalport::flash_inference", "metalport::symbolic_sdpa"),
                "Expected an ATen inference graph",
            )
            if schema.is_mutable:
                for i, arg in enumerate(schema.arguments):
                    if arg.alias_info and arg.alias_info.is_write:
                        target = (
                            node.args[i]
                            if i < len(node.args)
                            else node.kwargs.get(arg.name)
                        )
                        if isinstance(target, torch.fx.Node) and target in state:
                            writes.add(node)
                        require(
                            isinstance(target, torch.fx.Node)
                            and (
                                target not in aliases
                                or (target in state and _state_update(node, target))
                            ),
                            "Dynamic replay cannot update external state",
                        )
            if any(r.alias_info for r in schema.returns) and aliases.intersection(
                node.all_input_nodes
            ):
                aliases.add(node)
                if (
                    node.args
                    and isinstance(node.args[0], torch.fx.Node)
                    and node.args[0] in state
                ):
                    state.add(node)
            if (
                node.target == torch.ops.aten.embedding.default
                and node.args[1] in inputs
            ):
                table, index = node.args[:2]
                rows = table.meta["val"].shape[0]
                # Symbolic table lengths need a check against the live
                # activation at use, just like an index computed in the graph.
                if type(rows) is int:
                    slot = inputs.index(index)
                    indices[slot] = min(rows, indices.get(slot, rows))
        if node.op != "output":
            for val in torch.utils._pytree.tree_leaves(node.meta.get("val")):
                if isinstance(val, torch.Tensor):
                    # Export lifts literal constructors (including mask sentinels)
                    # to CPU constants before their explicit copy to MPS.
                    literal = (
                        val.is_cpu
                        and val.numel() <= 4096
                        and (
                            node.op == "get_attr"
                            or node.target == torch.ops.aten.lift_fresh_copy.default
                        )
                        and all(
                            u.target
                            in (
                                torch.ops.aten.lift_fresh_copy.default,
                                torch.ops.aten._assert_tensor_metadata.default,
                                torch.ops.aten.to.dtype_layout,
                                torch.ops.aten.to.device,
                            )
                            for u in node.users
                        )
                    )
                    if val.is_cpu and val.ndim == 0:
                        # Export can lift a scalar literal before a mask fill
                        # or arithmetic with an MPS tensor (e.g. 1 - mask).
                        # No CPU arithmetic or tensor-valued masks are allowed.
                        aten = torch.ops.aten
                        if node.target == aten.lift_fresh_copy.default:
                            literal = literal or all(
                                u.target == aten.detach_.default for u in node.users
                            )
                        elif (
                            node.target == aten.detach_.default
                            and node.args[0].target == aten.lift_fresh_copy.default
                        ):

                            def scalar_use(user):
                                if user.target == aten.masked_fill.Tensor:
                                    return user.args[2] is node
                                if user.target not in (
                                    aten.add.Tensor,
                                    aten.sub.Tensor,
                                    aten.mul.Tensor,
                                ):
                                    return False
                                left, right = user.args[:2]
                                other = right if left is node else left
                                return (
                                    node in (left, right)
                                    and isinstance(other, torch.fx.Node)
                                    and isinstance(other.meta.get("val"), torch.Tensor)
                                    and other.meta["val"].is_mps
                                    and user.meta["val"].is_mps
                                )

                            literal = all(scalar_use(u) for u in node.users)
                    require(
                        val.is_mps or literal,
                        f"Non-MPS tensor in dynamic graph at {node.name}",
                    )
    return indices, writes


def _positional(module, count):
    # The 2.9 export guard generator can emit unbound locals for *args.
    # Give each argument an explicit name and preserve all export guards.
    graph = torch.fx.Graph()
    inputs = tuple(graph.placeholder(f"arg{i}") for i in range(count))
    graph.output(graph.call_module("model", inputs))
    return torch.fx.GraphModule({"model": module}, graph).eval()


def _restore_ops(program, fuse):
    """Restore operations temporarily wrapped to preserve symbolic dimensions."""
    changed = False
    for node in program.graph.nodes:
        if node.target == torch.ops.metalport.symbolic_conv2d.default:
            node.target = torch.ops.aten.conv2d.default
            changed = True
        if node.target == torch.ops.metalport.state_copy.default:
            node.target = torch.ops.aten.copy_.default
            changed = True
        if (
            fuse not in (True, "sdpa")
            and node.target == torch.ops.metalport.symbolic_sdpa.default
        ):
            # Keep the native implementation and reduction order.
            node.target = torch.ops.aten.scaled_dot_product_attention.default
            node.kwargs = dict(scale=node.args[6], enable_gqa=node.args[7])
            node.args = node.args[:6]
            changed = True
    if changed:
        program.recompile()


class DynamicGraph:
    """One exported FX graph, with guarded tensor arguments and fresh results."""

    def __init__(
        self,
        module,
        args,
        shapes,
        fuse,
        mutable_inputs=(),
        state_mode="staged",
        mutable_buffers=(),
        pool=None,
    ):
        require(
            torch.is_inference_mode_enabled()
            and isinstance(module, torch.nn.Module)
            and all(not m.training for m in module.modules()),
            "Use an eval module inside torch.inference_mode()",
        )
        require(
            (
                type(fuse) is bool
                or type(fuse) is str
                and fuse in ("scores", "auto", "sdpa")
            )
            and isinstance(args, tuple)
            and len(args) > 0
            and isinstance(shapes, tuple)
            and len(shapes) == len(args),
            "Pass matching tuples of tensors and dimension maps",
        )
        require(
            type(mutable_inputs) is tuple
            and all(type(i) is int and 0 <= i < len(args) for i in mutable_inputs)
            and len(set(mutable_inputs)) == len(mutable_inputs),
            "Expected unique mutable input positions",
        )
        require(
            type(state_mode) is str and state_mode in ("staged", "journal"),
            "Invalid state mode",
        )
        self.journal = state_mode == "journal"
        require(
            type(mutable_buffers) is tuple, "Pass mutable_buffers as a tuple of names"
        )
        self._bound = None
        if mutable_buffers:
            from .graph_buffers import BoundBuffers

            self._bound = BoundBuffers(module, mutable_buffers)
            self.protected = self._bound.check()
            mutable_inputs += tuple(range(len(args), len(args) + len(mutable_buffers)))
            args += self._bound.values
            shapes += tuple({} for _ in mutable_buffers)
            module = self._bound.lift()
        else:
            self.protected = (
                tuple(module.parameters()) + tuple(module.buffers())
                if mutable_inputs
                else ()
            )
        if pool is not None:
            from .graph import _GraphPool

            require(
                type(pool) is _GraphPool and mutable_inputs and not self.journal,
                "A shared staging pool requires staged mutable inputs",
            )
            pool._check_owner()
        self._pool = pool
        self._running = False
        self.mutable_inputs = mutable_inputs
        self.thread = get_ident()
        self.specs = []
        ranges = {}
        for x, axes in zip(args, shapes):
            require(
                type(x) is torch.Tensor
                and type(axes) is dict
                and all(type(i) is int and 0 <= i < x.ndim for i in axes),
                "Use tensor arguments and nonnegative dynamic axes",
            )
            shape = list(x.shape)
            for i, dim in axes.items():
                spec = _dim(dim)
                require(
                    ranges.setdefault(spec[0], spec) == spec,
                    "Inconsistent dimension bounds",
                )
                shape[i] = spec
            self.specs.append((x.dtype, shape))
        self.identities = _identities(args)
        self.indices = {}
        self.validate(args)
        try:
            sig = inspect.signature(module.forward)
            if any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values()):
                module = _positional(module, len(args))
            exported = _export(
                module,
                self._stage(args),
                shapes,
                fuse in (True, "sdpa"),
                bool(mutable_inputs),
            )
            require(
                not exported.graph_signature.buffers_to_mutate
                and (
                    not exported.graph_signature.user_inputs_to_mutate
                    or bool(mutable_inputs)
                ),
                "Dynamic replay cannot update external state",
            )
            program = exported.module()
            # Branches and loop bodies are separate FX graphs. Processing just
            # the entry point would leave their reads and device use unchecked.
            graphs = tuple(
                part
                for part in program.modules()
                if isinstance(part, torch.fx.GraphModule)
            )
            for part in graphs:
                _restore_ops(part, fuse)
        except Unsupported:
            raise
        except Exception as exc:
            raise Unsupported(f"Cannot export dynamic inference graph: {exc}") from exc
        self.indices, writes = _check_graph(program.graph, mutable_inputs)
        for part in graphs[1:]:
            # A branch may read state, but external writes must remain visible
            # to the outer transaction. No input preflight on untaken paths.
            _check_graph(part.graph)
        self.fusions = 0
        self.replays = 0
        if fuse:
            if fuse in ("scores", "auto"):
                from .compiler.score_epilogue import lower
            else:
                from .compiler.fuse_attention import lower

            options = {"sdpa_only": True} if fuse == "sdpa" else {}
            self.fusions = sum(lower(part, **options) for part in reversed(graphs))
            require(
                fuse == "auto" or self.fusions > 0,
                "No supported attention region found",
            )
        self.native_sdpa_sites = sum(
            n.target == torch.ops.aten.scaled_dot_product_attention.default
            for part in graphs
            for n in part.graph.nodes
        )
        self._state = ReplayState(
            program, mutable_inputs, writes, self.journal, nested=graphs[1:]
        )
        self.checked_indices = self._state.checked_indices
        self._rng_state = None
        self.program = program

    def validate(self, args):
        require(
            self.thread == get_ident() and torch.is_inference_mode_enabled(),
            "Use the capture thread in torch.inference_mode()",
        )
        require(len(args) == len(self.specs), "Unexpected argument count")
        require(
            _identities(args) == self.identities, "Input identity relationships changed"
        )
        actual = {}
        for i, (x, (dtype, shape)) in enumerate(zip(args, self.specs)):
            require(
                type(x) is torch.Tensor
                and x.is_mps
                and x.dtype == dtype
                and x.ndim == len(shape)
                and x.layout == torch.strided
                and x.is_contiguous()
                and not x.is_neg()
                and not x.is_conj()
                and 0 < x.numel() < 2**31,
                "Expected matching contiguous MPS inputs",
            )
            for value, spec in zip(x.shape, shape):
                if type(spec) is int:
                    require(value == spec, "Static dimension changed")
                else:
                    name, lo, hi = spec
                    require(
                        lo <= value <= hi and actual.setdefault(name, value) == value,
                        f"Invalid dynamic dimension {name}",
                    )
            if i in self.indices:
                require(
                    bool(((x >= 0) & (x < self.indices[i])).all()),
                    "Embedding index out of bounds",
                )

    def _stage(self, args, *, clone=True):
        if not self.mutable_inputs:
            return args
        staged = list(args)
        for i in self.mutable_inputs:
            x = args[i]
            ptr = x.untyped_storage().data_ptr()
            require(
                not x.requires_grad
                and (not self.journal or x.storage_offset() == 0)
                and all(
                    (
                        ptr != y.untyped_storage().data_ptr()
                        if self.journal
                        else not _overlap(x, y)
                    )
                    for j, y in enumerate(args)
                    if j != i
                )
                and all(
                    ptr != t.untyped_storage().data_ptr()
                    for t in self.protected
                    if t.is_mps
                ),
                "Expected disjoint mutable inputs",
            )
            if clone:
                staged[i] = x.clone()
        return tuple(staged)

    def manual_seed(self, seed):
        """Give this graph an isolated MPS random sequence.

        Seeded replay temporarily borrows the default MPS generator. The
        caller must exclude unrelated MPS random draws during these calls.
        """
        require(current() is None, "Seed outside a replay transaction")
        require(self.program is not None, "Dynamic graph was reset")
        require(
            self.thread == get_ident() and type(seed) is int and 0 <= seed < 2**63,
            "Seed on the capture thread with a nonnegative signed 64-bit integer",
        )
        with _rng_lock:
            outside = torch.mps.get_rng_state()
            try:
                torch.mps.manual_seed(seed)
                self._rng_state = torch.mps.get_rng_state()
            finally:
                torch.mps.set_rng_state(outside)
        return self

    def get_rng_state(self):
        """Copy the private MPS generator state established by manual_seed."""
        require(
            self.thread == get_ident() and self._rng_state is not None,
            "Seed the graph on its capture thread first",
        )
        return self._rng_state.clone()

    def set_rng_state(self, state):
        """Restore a private state without consuming the default generator."""
        require(
            current() is None
            and self.thread == get_ident()
            and self.program is not None,
            "Restore on the capture thread outside a replay transaction",
        )
        require(
            type(state) is torch.Tensor
            and state.is_cpu
            and state.dtype == torch.uint8
            and state.shape == torch.mps.get_rng_state().shape
            and state.is_contiguous(),
            "Expected an MPS generator state",
        )
        generator = torch.Generator(device="mps")
        generator.set_state(state)
        self._rng_state = generator.get_state()
        return self

    def replay(self, *args):
        group = current()
        if group is not None:
            return group.run(self, args)
        return self._execute(args)

    def _execute(self, args, undo=None):
        require(self.program is not None, "Dynamic graph was reset")
        if self._bound is not None:
            self._bound.check()
            args += self._bound.values
        self.validate(args)
        require(not self._running, "Recursive dynamic graph replay")
        self._running = True
        try:
            staged = self._stage(args, clone=not self.journal and self._pool is None)
            if self._pool is not None:
                return self._pool._run_staged(
                    args,
                    self.mutable_inputs,
                    lambda values: self._run(args, values, undo),
                )
            return self._run(args, staged, undo)
        finally:
            self._running = False

    def _run(self, args, staged, undo):
        if self._rng_state is None:
            result = self._state.run(self.program, args, staged, undo)
        else:
            # Advance the graph sequence only after state commit succeeds.
            with _rng_lock:
                outside = torch.mps.get_rng_state()
                try:
                    torch.mps.set_rng_state(self._rng_state)
                    result = self._state.run(self.program, args, staged, undo)
                    self._rng_state = torch.mps.get_rng_state()
                finally:
                    torch.mps.set_rng_state(outside)
        self.replays += 1
        return result

    def reset(self):
        require(current() is None, "Reset outside a replay transaction")
        require(
            self.thread == get_ident() and not self._running,
            "Reset on the capture thread outside replay",
        )
        self._pool = None
        self._state = None
        self._rng_state = None
        self.program = None
        self._bound = None
        self.protected = ()
