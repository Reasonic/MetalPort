"""Explicit translation of reviewed two-stage TensorRT plugin source.

The CUDA ABI is (const float *src, float *dst, int count) at each stage.
Only a caller-provided allowlist selects source. Serialized engines and their
embedded code are never loaded here.
"""

from collections import OrderedDict
import hashlib
import threading
import torch
from .runtime import Unsupported


class LinearPlugin:
    """One contiguous FP32 scratch tensor, with the same shape as input/output."""

    def __init__(self, descriptor, *, sources):
        from .compiler.frontend import cuda

        if (
            type(descriptor) is not dict
            or set(descriptor)
            != {"namespace", "name", "version", "source", "workspace"}
            or any(type(v) is not str for v in descriptor.values())
        ):
            raise Unsupported("Expected an explicit plugin descriptor")
        key = tuple(descriptor[k] for k in ("namespace", "name", "version"))
        if key not in sources or descriptor["workspace"] != "one float32 per element":
            raise Unsupported("Unknown plugin or workspace convention")
        code, first, second = sources[key]
        if hashlib.sha256(code.encode()).hexdigest() != descriptor["source"]:
            raise Unsupported("Plugin source mismatch")
        self.stages = (cuda(code, first), cuda(code, second))

        expected = (("read", "float"), ("write", "float"), ("scalar", "i32"))
        if any(k.parameters != expected for k in self.stages):
            raise Unsupported("Unexpected plugin stage ABI")

    def __call__(self, x, workspace):
        if torch.is_grad_enabled() or torch.is_autocast_enabled("mps"):
            raise Unsupported("Use inference mode without autocast")
        for t in (x, workspace):
            if (
                type(t) is not torch.Tensor
                or t.is_neg()
                or not t.is_mps
                or t.dtype != torch.float32
                or not t.is_contiguous()
                or t.storage_offset()
                or t.requires_grad
                or not 0 < t.numel() < 2**31
            ):
                raise Unsupported("Expected dense MPS FP32 storage")
        if x.shape != workspace.shape or x.data_ptr() == workspace.data_ptr():
            raise Unsupported("Expected a separate full-sized plugin workspace")
        # Never publish the scratch buffer from an incomplete plugin call.
        if workspace.is_inference() and not torch.is_inference_mode_enabled():
            raise Unsupported("Expected inference mode for an inference workspace")
        staged = torch.empty_like(x)
        output = torch.empty_like(x)
        n = x.numel()
        for kernel, src, dst in zip(self.stages, (x, staged), (staged, output)):
            kernel.launch(((n + 31) // 32,), (32,), (src, dst, n), full=True)
        workspace.copy_(staged)
        return output


def _shape(binding, mode):
    if (
        type(binding) is not dict
        or binding.get("mode") != "TensorIOMode." + mode
        or binding.get("dtype") != "DataType.FLOAT"
    ):
        raise Unsupported("Expected a named FP32 binding")
    dims = binding.get("shape")
    if (
        type(dims) is not list
        or not 1 <= len(dims) <= 8
        or any(type(x) is not int for x in dims)
        or any(x <= 0 for x in dims[1:])
        or (dims[0] != -1 and dims[0] <= 0)
    ):
        raise Unsupported("Only the batch dimension may be dynamic")
    return tuple(dims)


class SourceEngine:
    """Apply a trusted single-input TensorRT build contract to its exact ONNX source.

    A supplied plugin must be a reviewed shape-preserving final stage. The
    report is caller-provided metadata. No serialized plan is interpreted.
    """

    def __init__(self, path, report, *, sources=None):
        from .onnx_graph import ONNXGraph

        if (
            type(report) is not dict
            or type(report.get("source")) is not str
            or "plugin" not in report
        ):
            raise Unsupported("Missing source engine metadata")
        graph = ONNXGraph(path, expected_sha256=report["source"])
        bindings = report.get("bindings")
        if (
            graph.tokens
            or graph.input == graph.output
            or type(bindings) is not dict
            or set(bindings) != {graph.input, graph.output}
        ):
            raise Unsupported("Source and engine names disagree")
        self.input = graph.input
        self.output = graph.output
        self.in_shape = _shape(bindings[self.input], "INPUT")
        self.out_shape = _shape(bindings[self.output], "OUTPUT")
        original = graph.shapes
        if self.in_shape[0] != self.out_shape[0] or any(
            tuple(-1 if type(d) is str else d for d in src) != dest
            for src, dest in zip(original, (self.in_shape, self.out_shape), strict=True)
        ):
            raise Unsupported("Source and engine dimensions disagree")
        if self.in_shape[0] == -1:
            profile = report.get("profile")
            if (
                type(profile) is not list
                or len(profile) != 3
                or any(
                    type(row) is not list
                    or len(row) != len(self.in_shape)
                    or any(type(d) is not int for d in row)
                    or tuple(row[1:]) != self.in_shape[1:]
                    for row in profile
                )
                or not 0 < profile[0][0] <= profile[1][0] <= profile[2][0]
            ):
                raise Unsupported("Invalid dynamic engine profile")
            self.minimum, self.maximum = profile[0][0], profile[-1][0]
        else:
            if report.get("profile") != []:
                raise Unsupported("Unexpected static engine profile")
            self.minimum = self.maximum = self.in_shape[0]
        self.plugin = (
            None
            if report["plugin"] is None
            else LinearPlugin(
                report["plugin"], sources={} if sources is None else sources
            )
        )
        self._graph = graph

    def _input(self, inputs):
        if (
            not torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled("mps")
            or type(inputs) is not dict
            or set(inputs) != {self.input}
        ):
            raise Unsupported("Expected one named input under FP32 inference")
        x = inputs[self.input]
        if (
            type(x) is not torch.Tensor
            or not x.is_mps
            or x.dtype != torch.float32
            or not x.is_contiguous()
            or x.storage_offset()
            or x.requires_grad
            or x.is_neg()
            or x.ndim != len(self.in_shape)
            or x.shape[1:] != self.in_shape[1:]
            or not self.minimum <= x.shape[0] <= self.maximum
        ):
            raise Unsupported("Input outside engine profile")
        return x

    def _finish(self, x, y, workspace):
        if y.shape != (x.size(0), *self.out_shape[1:]):
            raise Unsupported("Output outside engine profile")
        if self.plugin is None:
            if workspace is not None:
                raise Unsupported("Unexpected workspace")
            result = y.clone()
        else:
            if (
                type(workspace) is not torch.Tensor
                or not workspace.is_mps
                or workspace.untyped_storage().data_ptr()
                == x.untyped_storage().data_ptr()
            ):
                raise Unsupported("Expected independent plugin workspace")
            result = self.plugin(y, workspace)
        return {self.output: result}

    def __call__(self, inputs, *, workspace=None):
        x = self._input(inputs)
        return self._finish(x, self._graph(x), workspace)

    def capture(self, inputs):
        """Bind one shape and input allocation. Replay the ONNX portion via ATen."""
        return _Bound(self, self._input(inputs))

    def capture_profile(self, *, max_cached_shapes=4):
        """Lazily capture leading-batch sizes with privately owned input buffers."""
        return _Profile(self, max_cached_shapes)


class _Profile:
    """Thread-local bindings for one verified source engine and build profile."""

    def __init__(self, engine, limit):
        if type(limit) is not int or not 1 <= limit <= 32:
            raise Unsupported("Expected a cache capacity between 1 and 32")
        self._limit = limit
        self._engine = engine
        self._owner = threading.get_ident()
        self._cache = OrderedDict()

    @property
    def cached_batches(self):
        return tuple(self._cache)

    def _check(self):
        if threading.get_ident() != self._owner:
            raise Unsupported("Cross-thread engine profile use")

    def __call__(self, inputs, *, workspace=None):
        self._check()
        engine = self._engine
        if engine is None:
            raise Unsupported("Engine profile released")
        x = engine._input(inputs)
        # The private staging copy must not bypass the caller's alias check.
        if engine.plugin is not None and (
            type(workspace) is not torch.Tensor or not workspace.is_mps
            or workspace.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        ):
            raise Unsupported("Expected independent plugin workspace")
        n = x.shape[0]
        bound = self._cache.get(n)
        fresh = bound is None
        if fresh:
            bound = engine.capture({engine.input: torch.empty_like(x)})
        try:
            bound.x.copy_(x)
            outputs = bound(workspace=workspace)
        except BaseException:
            # Discard a potentially partially executed graph. A failed new
            # shape must never evict another valid binding.
            self._cache.pop(n, None)
            bound.close()
            raise
        if fresh and len(self._cache) == self._limit:
            self._cache.popitem(last=False)[1].close()
        self._cache[n] = bound
        self._cache.move_to_end(n)
        return outputs

    def close(self):
        self._check()
        while self._cache:
            self._cache.popitem()[1].close()
        self._engine = None


class _Bound:
    def __init__(self, engine, x):
        from .graph import capture_with_backend

        self.engine = engine
        self.x = x
        # Keep the native graph's full-allocation invariant for sliced inputs.
        self.signature = self._signature()
        self.bound = (
            x.clone()
            if x._base is not None or x.untyped_storage().nbytes() != x.nbytes
            else x
        )
        self.graph, self.y = capture_with_backend("aten", engine._graph, self.bound)

    def _signature(self):
        return (
            tuple(self.x.shape),
            self.x.stride(),
            self.x.untyped_storage()._cdata,
            self.x.data_ptr(),
        )

    def __call__(self, *, workspace=None):
        if self.graph is None:
            raise Unsupported("Binding released")
        self.engine._input({self.engine.input: self.x})
        if self._signature() != self.signature:
            raise Unsupported("Engine binding changed")
        if self.bound is not self.x:
            self.bound.copy_(self.x)
        self.graph.replay()
        return self.engine._finish(self.x, self.y, workspace)

    def close(self):
        if self.graph is not None:
            self.graph.reset()
            self.graph = self.bound = self.x = self.y = None
