"""Shape-polymorphic inference using torch.export and optional Metal fusion."""

from contextlib import nullcontext
from threading import RLock
import inspect
import operator
from threading import get_ident

import torch
from .runtime import Unsupported
from .graph_ops import require


_export_lock = RLock()


def _export(module, args, shapes, fuse):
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

        if fuse:
            from .compiler import flash_export  # noqa: F401
            from .compiler.attention_layout import ExportRouting
        token = export_attention.set(fuse)
        try:
            with cache, ExportRouting() if fuse else nullcontext():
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


def _identities(args):
    seen = {}
    return tuple(seen.setdefault(id(x), i) for i, x in enumerate(args))


def _check_graph(graph):
    """Allow scratch mutation, never writes to arguments, parameters or their views."""
    aliases = set()
    indices = {}
    inputs = []
    for node in graph.nodes:
        if node.op == "placeholder":
            inputs.append(node)
        if node.op in ("placeholder", "get_attr"):
            aliases.add(node)
        elif node.op == "call_function":
            schema = getattr(node.target, "_schema", None)
            if schema is None:
                if node.target == operator.getitem and node.args[0] in aliases:
                    aliases.add(node)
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
                        require(
                            isinstance(target, torch.fx.Node) and target not in aliases,
                            "Dynamic replay cannot update external state",
                        )
            if any(r.alias_info for r in schema.returns) and aliases.intersection(
                node.all_input_nodes
            ):
                aliases.add(node)
            if (
                node.target == torch.ops.aten.embedding.default
                and node.args[1] in inputs
            ):
                table, index = node.args[:2]
                rows = table.meta["val"].shape[0]
                require(type(rows) is int, "Expected fixed embedding vocabulary")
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
                    require(
                        val.is_mps or literal,
                        f"Non-MPS tensor in dynamic graph at {node.name}",
                    )
    return indices


def _checked_index(table, index, dim, source=None, axis=None):
    limit = table.numel() if dim is None else table.size(dim)
    # A selector can address any row of its source, even for topk(1).
    # A smaller table needs the same value check as an external route.
    if source is None or source.size(axis) > limit:
        require(
            bool(((index >= 0) & (index < limit)).all()), "Dynamic index out of bounds"
        )
    return index


def _selector(index):
    # Only pass through views that preserve integer values.
    aten = torch.ops.aten
    while index.target in (
        aten.unsqueeze.default,
        aten.expand.default,
        aten.view.default,
        aten.reshape.default,
        aten.transpose.int,
    ):
        index = index.args[0]
    if index.target == operator.getitem and index.args[1] == 1:
        producer = index.args[0]
        if producer.target == aten.topk.default:
            axis = producer.args[2] if len(producer.args) > 2 else -1
            return producer.args[0], axis
    return None, None


def _guard_indices(program):
    """Check actual replay indices immediately before the corresponding read."""
    aten = torch.ops.aten
    graph = program.graph
    count = 0
    mutable = False
    for node in list(graph.nodes):
        mutable |= getattr(getattr(node.target, "_schema", None), "is_mutable", False)
        if node.target in (aten.gather.default, aten.index_select.default):
            slot, dim = 2, node.args[1]
        elif node.target == aten.take_along_dim.default:
            slot, dim = 1, node.args[2] if len(node.args) > 2 else None
        elif node.target == aten.embedding.default:
            if node.args[1].op == "placeholder":
                continue  # Already checked during argument validation.
            slot, dim = 1, 0
        else:
            continue
        args = list(node.args)
        index = args[slot]
        source, axis = (None, None) if mutable else _selector(index)
        with graph.inserting_before(node):
            checked = graph.call_function(
                _checked_index, (args[0], index, dim, source, axis)
            )
            checked.meta.update(index.meta)
        args[slot] = checked
        node.args = tuple(args)
        count += 1
    if count:
        graph.lint()
        program.recompile()
    return count


def _positional(module, count):
    # The 2.9 export guard generator can emit unbound locals for *args.
    # Give each argument an explicit name and preserve all export guards.
    graph = torch.fx.Graph()
    inputs = tuple(graph.placeholder(f"arg{i}") for i in range(count))
    graph.output(graph.call_module("model", inputs))
    return torch.fx.GraphModule({"model": module}, graph).eval()


class DynamicGraph:
    """One exported FX graph, with guarded tensor arguments and fresh results."""

    def __init__(self, module, args, shapes, fuse):
        require(
            torch.is_inference_mode_enabled()
            and isinstance(module, torch.nn.Module)
            and all(not m.training for m in module.modules()),
            "Use an eval module inside torch.inference_mode()",
        )
        require(
            type(fuse) is bool
            and isinstance(args, tuple)
            and len(args) > 0
            and isinstance(shapes, tuple)
            and len(shapes) == len(args),
            "Pass matching tuples of tensors and dimension maps",
        )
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
        require(ranges, "Specify at least one dynamic dimension")
        self.identities = _identities(args)
        self.indices = {}
        self.validate(args)
        try:
            sig = inspect.signature(module.forward)
            if any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values()):
                module = _positional(module, len(args))
            exported = _export(module, args, shapes, fuse)
            require(
                not exported.graph_signature.buffers_to_mutate
                and not exported.graph_signature.user_inputs_to_mutate,
                "Dynamic replay cannot update external state",
            )
            program = exported.module()
        except Unsupported:
            raise
        except Exception as exc:
            raise Unsupported(f"Cannot export dynamic inference graph: {exc}") from exc
        self.indices = _check_graph(program.graph)
        self.fusions = 0
        self.replays = 0
        if fuse:
            from .compiler.fuse_attention import lower

            self.fusions = lower(program)
            require(self.fusions > 0, "No supported attention region found")
        self.checked_indices = _guard_indices(program)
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

    def replay(self, *args):
        require(self.program is not None, "Dynamic graph was reset")
        self.validate(args)
        result = self.program(*args)
        torch.mps.synchronize()
        self.replays += 1
        return result

    def reset(self):
        self.program = None
