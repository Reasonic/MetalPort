"""Bounded inference capture using MPSGraph or an ordered ATen program.

Only fixed, disjoint PyTorch MPS allocations are bound. Replay is synchronous
and does not invoke the original Python function. Index guards and optional
seed generation use PyTorch before launching the native executable.
"""
from contextlib import contextmanager, nullcontext
import ctypes as C
from functools import lru_cache
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import get_ident, local
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .runtime import Unsupported

_active = local()
_REVISIONS = {
    "5811a8d7da873dd699ff6687092c225caffcf1bb",  # torch 2.9.1
    "08187d9e0fba026dc8217405802ab5381dc88d90",  # torch 2.14.0
}
_OPS = {
    "aten.add.Tensor": 1, "aten.add_.Tensor": 1,
    "aten.sub.Tensor": 2, "aten.sub_.Tensor": 2,
    "aten.mul.Tensor": 3, "aten.mul_.Tensor": 3,
    "aten.relu.default": 5,
    "aten.sigmoid.default": 6, "aten.copy_.default": 7,
    "aten.silu.default": 9,
}


_KINDS = {torch.float32: 0, torch.bfloat16: 1, torch.int64: 2, torch.int32: 3,
          torch.float16: 0, torch.bool: 4}


@lru_cache(maxsize=1)
def _stage_input_silu():
    # On macOS 15 the tested 2.14 MPS SiLU differs from MPSGraph's exp/div.
    # Round externally supplied activations once before graph consumers.
    return (torch.version.git_version == "08187d9e0fba026dc8217405802ab5381dc88d90"
            and platform.mac_ver()[0].split(".")[0] == "15")


class _Node(C.Structure):
    _fields_ = [(k, C.c_int) for k in ("op", "left", "right", "ndim", "item", "kind")] + [
        ("dims", C.c_int * 5), ("ptr", C.c_void_p), ("third", C.c_int), ("scalar", C.c_float),
        ("axis", C.c_int), ("offset", C.c_int), ("mask", C.c_int)]


@lru_cache(maxsize=1)
def _library():
    if (sys.platform != "darwin" or torch.version.git_version not in _REVISIONS
            or not torch.backends.mps.is_available()):
        raise Unsupported("Graph binding requires the tested PyTorch MPS build")
    with tempfile.TemporaryDirectory(prefix="metalport-graph-") as folder:
        target = Path(folder) / "graph.dylib"
        cmd = ["/usr/bin/xcrun", "clang++", "-std=c++17", "-fobjc-arc", "-fblocks",
               "-dynamiclib", "-framework", "Foundation", "-framework", "Metal",
               "-framework", "MetalPerformanceShadersGraph",
               str(Path(__file__).with_suffix(".mm")), "-o", str(target)]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=90)
            lib = C.CDLL(str(target))
        except (OSError, subprocess.SubprocessError) as exc:
            raise Unsupported("Cannot build MPSGraph bridge with local Xcode tools") from exc
    lib.new_pool.argtypes = []
    lib.new_pool.restype = C.c_void_p
    lib.free_pool.argtypes = [C.c_void_p]
    lib.free_pool.restype = None
    lib.pool_bytes.argtypes = [C.c_void_p]
    lib.pool_bytes.restype = C.c_size_t
    lib.seed_graph.argtypes = [C.c_void_p, C.c_uint64]
    lib.seed_graph.restype = C.c_bool
    lib.compile_graph_v2.argtypes = [C.POINTER(_Node), C.c_int, C.c_void_p]
    lib.compile_graph_v2.restype = C.c_void_p
    lib.replay.argtypes = [C.c_void_p]
    lib.replay.restype = C.c_bool
    lib.dispose.argtypes = [C.c_void_p]
    lib.dispose.restype = None
    return lib


def _dense(t):
    expected = 1
    for stride, size in sorted(zip(t.stride(), t.shape)):
        if size > 1:
            if stride != expected:
                return False
            expected *= size
    return True


def _metadata(t, dense=False):
    if (type(t) not in (torch.Tensor, torch.nn.Parameter) or t.device.type != "mps"
            or (t.requires_grad and type(t) is not torch.nn.Parameter) or t.layout != torch.strided or t.is_neg() or t.is_conj()
            or t.dtype not in _KINDS or t.ndim > 5
            or not (t.is_contiguous() or dense and _dense(t)) or t.storage_offset() or t._base is not None
            or not 0 < t.numel() < 2**29):
        raise Unsupported("Graphs require contiguous, non-view MPS tensors without gradients")
    storage = t.untyped_storage()
    if storage.nbytes() != t.numel() * t.element_size() or not storage.data_ptr():
        raise Unsupported("Graph tensors must own complete allocations")
    return (storage.data_ptr(), storage._cdata, tuple(t.shape), t.stride(), t.dtype)


class _Capture(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.nodes = []
        self.bindings = {}
        self.latest = {}
        self.transposed = {}
        self.written = set()
        self.failed = False
        self.dense_outputs = set()
        self.silu_inputs = {}

    extended = False
    random = False

    def register(self, t):
        if not self.extended and (not isinstance(t, torch.Tensor) or not 1 <= t.ndim <= 4 or not t.is_floating_point()):
            raise Unsupported("Basic graph tensors must be floating point with rank 1 to 4")
        meta = _metadata(t, id(t) in self.dense_outputs)
        ptr = meta[0]
        if ptr in self.bindings:
            old, expected = self.bindings[ptr]
            if old is not t or expected != meta:
                raise Unsupported("Graph tensor aliases or metadata changes")
        else:
            self.bindings[ptr] = t, meta
        return ptr

    def node(self, t, op=0, a=-1, b=-1):
        ptr = self.register(t)
        if ptr in self.latest:
            if not op:
                return self.latest[ptr]
            prev = self.nodes[self.latest[ptr]]
            if prev.op:
                prev.ptr = None
        self.latest[ptr] = len(self.nodes)
        self.nodes.append(_Node(op, a, b, max(1, t.ndim), t.element_size(),
                                _KINDS[t.dtype], (C.c_int * 5)(*(tuple(t.shape) or (1,))), ptr))
        if op:
            self.written.add(ptr)
        return self.latest[ptr]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        try:
            return self.record(str(func), args, kwargs or {})
        except BaseException:
            self.failed = True
            raise

    def linear(self, x, weight, bias, *, batched=False):
        # A rank-two Linear decomposes to a metadata-only transpose
        # followed by mm or addmm. Only this read-only view is permitted.
        self.register(x)
        view = self.transposed.get(id(weight))
        if view:
            original = view[1]
            if self.register(original) in self.written:
                raise Unsupported("Cannot transpose mutable graph state")
            source = self.node(original)
            shape = tuple(reversed(original.shape))
            b = len(self.nodes)
            self.nodes.append(_Node(8, source, -1, 2, original.element_size(),
                                    original.dtype == torch.bfloat16, (C.c_int * 5)(*shape), None))
        else:
            b = self.node(weight)
        if (x.ndim < 2 or (not batched and x.ndim != 2) or weight.ndim != 2
                or x.shape[-1] != weight.shape[0] or x.dtype != weight.dtype
                or (x.numel() // x.shape[-1]) * weight.shape[1] >= 2**29):
            raise Unsupported("Graph matrix dimensions or type")
        out = torch.empty((*x.shape[:-1], weight.shape[1]), device=x.device, dtype=x.dtype)
        product = self.node(out, 4, self.node(x), b)
        if bias is not None:
            self.register(bias)
            if bias.shape not in (out.shape, (out.shape[-1],)) or bias.dtype != out.dtype:
                raise Unsupported("Graph linear bias")
            self.node(out, 1, product, self.node(bias))
        return out

    def attention(self, q, k, v, attn_mask=None, dropout_p=0., is_causal=False,
                  *, scale=None, enable_gqa=False):
        if attn_mask is not None or dropout_p or enable_gqa or scale is not None:
            raise Unsupported("Graph attention requires default scaling, no mask, dropout or GQA")
        a, b, c = (self.node(t) for t in (q, k, v))
        if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.dtype != k.dtype
                or q.dtype != v.dtype or q.shape[:2] != k.shape[:2]
                or q.size(-1) != k.size(-1) or q.size(-1) not in (32, 64, 128)
                or max(q.size(2), k.size(2)) > 4096
                or q.numel() // q.size(-1) * k.size(2) > 2**26):
            raise Unsupported("Unsupported graph attention layout")
        result = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        ix = self.node(result, 13 if is_causal else 12, a, b)
        self.nodes[ix].third = c
        self.nodes[ix].scalar = q.size(-1) ** -.5
        return result

    def rms_norm(self, x, normalized_shape, weight=None, eps=None):
        a = self.node(x)
        if (weight is None or list(normalized_shape) != [x.size(-1)]
                or weight.shape != (x.size(-1),) or weight.dtype != x.dtype
                or eps is None or not 1e-12 <= eps <= 1):
            raise Unsupported("Graph RMSNorm requires a final-axis weight and explicit epsilon")
        result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        ix = self.node(result, 14, a, self.node(weight))
        self.nodes[ix].scalar = eps
        return result

    def record(self, name, args, kwargs):
        if name == "aten.scaled_dot_product_attention.default":
            return self.attention(*args, **kwargs)
        if name == "aten.rms_norm.default":
            return self.rms_norm(*args, **kwargs)
        if name == "aten.t.default" and len(args) == 1 and not kwargs:
            x = args[0]
            self.register(x)
            if x.ndim != 2:
                raise Unsupported("Only matrix weight transposes are supported")
            view = x.t()
            self.transposed[id(view)] = (view, x, tuple(view.shape), view.stride())
            return view
        if name == "aten.linear.default" and len(args) in (2, 3) and not kwargs:
            view = self.record("aten.t.default", (args[1],), {})
            return self.linear(args[0], view, args[2] if len(args) == 3 else None, batched=True)
        if name == "aten.mm.default" and len(args) == 2 and not kwargs:
            return self.linear(*args, None)
        if name == "aten.addmm.default" and len(args) == 3 and not kwargs:
            return self.linear(args[1], args[2], args[0])
        if name == "aten.gelu.default" and len(args) == 1 and kwargs in (
                {}, {"approximate": "none"}, {"approximate": "tanh"}):
            x = args[0]
            a = self.node(x)
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            self.node(out, 11 if kwargs.get("approximate") == "tanh" else 10, a)
            return out
        op = _OPS.get(name)
        if (op is None or len(args) != (1 if op in (5, 6, 9) else 2)
                or (kwargs and not (op in (1, 2) and kwargs == {"alpha": 1}))):
            raise Unsupported(f"Unsupported graph operation {name}")
        x = args[0]
        ptr = self.register(x)
        shape = x.shape
        b = -1
        if len(args) == 2:
            y = args[1]
            self.register(y)
            if x.dtype != y.dtype:
                raise Unsupported("Graph dtype promotion")
            if x.shape != y.shape:
                raise Unsupported("Graph broadcasting")
            b = self.node(y)
        if name.split(".")[1].endswith("_") and type(x) is torch.nn.Parameter:
            raise Unsupported("Graph parameters are read-only")
        if op == 7:
            self.node(x, op, b)
            return x
        if (op == 9 and _stage_input_silu() and not getattr(self, "_branch_depth", 0)
                and id(x) not in getattr(self, "views", {})
                and id(x) not in getattr(self, "constants", {})
                and ptr not in self.written and x.is_contiguous()):
            # Stage only pre-replay values. A view, a branch, or an input
            # written earlier in the graph must stay in its original order.
            if self.extended:
                self.inputs.add(ptr)
            if ptr not in self.silu_inputs:
                with torch.inference_mode(False), torch.no_grad():
                    self.silu_inputs[ptr] = (x, torch.empty_like(x))
            staged = self.silu_inputs[ptr][1]
            out = torch.empty_like(x)
            self.node(out, 7, self.node(staged))
            return out
        a = self.node(x)
        out = x if name.split(".")[1].endswith("_") else torch.empty(shape, dtype=x.dtype, device=x.device)
        self.node(out, op, a, b)
        return out

    def verify(self, *, replay=False):
        for view, t, shape, stride in self.transposed.values():
            if (tuple(view.shape) != shape or view.stride() != stride or view.storage_offset()
                    or view.data_ptr() != t.data_ptr()):
                raise Unsupported("Transposed graph storage changed")
        for t, expected in self.bindings.values():
            if _metadata(t, id(t) in self.dense_outputs) != expected:
                raise Unsupported("Graph storage or metadata changed")


class _GraphPool:
    def __init__(self):
        self.thread = get_ident()
        self._handle = None
        self._stages = {}
        self._leased = False
        self._reuses = 0

    def _check_owner(self):
        if self.thread != get_ident():
            raise Unsupported("Cross-thread graph pool use")

    @property
    def stage_bytes(self):
        """MPS tensor bytes retained for staged dynamic writes."""
        self._check_owner()
        return sum(t.nbytes for t in self._stages.values())

    @property
    def stage_reuses(self):
        self._check_owner()
        return self._reuses

    def _run_staged(self, args, slots, run):
        """Lease one reusable allocation per mutable argument position."""
        self._check_owner()
        if self._leased:
            raise Unsupported("Graph pool is already in use")
        self._leased = True
        staged = list(args)
        try:
            for k, i in enumerate(slots):
                src = args[i]
                buf = self._stages.get(k)
                if (
                    buf is None
                    or buf.shape != src.shape
                    or buf.dtype != src.dtype
                    or buf.stride() != src.stride()
                ):
                    buf = self._stages[k] = torch.empty_like(src)
                else:
                    self._reuses += 1
                staged[i] = buf.copy_(src)
            result = run(tuple(staged))
            # Hand ownership to the caller when a returned tensor or view
            # aliases scratch. Keep relationships between returned views.
            escaped = {
                v.untyped_storage().data_ptr()
                for v in torch.utils._pytree.tree_leaves(result)
                if isinstance(v, torch.Tensor)
            }
            for k in range(len(slots)):
                if self._stages[k].untyped_storage().data_ptr() in escaped:
                    del self._stages[k]
            return result
        except BaseException:
            # A failed program can leave references in a traceback. Never
            # make those buffers visible to a later replay.
            self._stages.clear()
            raise
        finally:
            self._leased = False

    @property
    def handle(self):
        self._check_owner()
        # ATen-only programs use the PyTorch allocator. Load the Objective-C++
        # bridge only if the pool is also passed to an MPSGraph capture.
        if self._handle is None:
            lib = _library()
            self._handle = lib.new_pool()
            if not self._handle:
                raise Unsupported("Unable to create Metal graph pool")
            self._dispose = weakref.finalize(self, lib.free_pool, self._handle)
        return self._handle

    @property
    def scratch_bytes(self):
        self._check_owner()
        return 0 if self._handle is None else _library().pool_bytes(self.handle)


def graph_pool_handle():
    """Reserve a serial graph pool. Allocate Metal scratch on first MPSGraph use."""
    return _GraphPool()


def is_current_stream_capturing():
    return getattr(_active, "busy", False)


def _queue(stream):
    from .placement import _active as placement
    pool = getattr(placement.get(), "_pool", None)
    if pool is not None:
        return pool.validate(stream)
    if stream is not None:
        raise Unsupported("Explicit graph streams require a native MetalPort stream pool")
    return None


class CUDAGraph:
    def __init__(self, *, backend="mpsgraph"):
        if backend not in ("mpsgraph", "aten"):
            raise Unsupported("Unknown graph backend")
        self._backend = backend
        self._capture = None
        self._handle = None
        self._thread = get_ident()
        self._pool = None
        self._seed = None
        self._context = None
        self._pending = None

    def manual_seed(self, seed):
        self._check()
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise Unsupported("Expected an unsigned 64-bit graph seed")
        self._finish_pending()
        if self._handle and self._capture.random and not _library().seed_graph(self._handle, seed):
            raise Unsupported("Failed to seed graph RNG")
        if self._backend == "aten" and self._capture is not None:
            self._capture.seed(seed)
        self._seed = seed
        return self

    def pool(self):
        self._check()
        if self._pool is None:
            raise Unsupported("Graph has no captured pool")
        return self._pool

    def capture_begin(self, pool=None, capture_error_mode="global"):
        self._check()
        ctx = graph(self, pool=pool, capture_error_mode=capture_error_mode, extended=True)
        ctx.__enter__()
        self._context = ctx

    def capture_end(self):
        if self._context is None or self._thread != get_ident():
            raise Unsupported("No manual graph capture on this thread")
        ctx, self._context = self._context, None
        ctx.__exit__(None, None, None)

    def _check(self):
        if get_ident() != self._thread or getattr(_active, "busy", False):
            raise Unsupported("Nested or cross-thread graph use")

    def _finish_pending(self):
        if self._pending is not None:
            # Pool shutdown also drains outstanding markers. The marker can
            # outlive the original selection context.
            self._pending.marker.done(True)
            self._pending = None

    @staticmethod
    def _check_writes(cap, writes):
        expected = {id(cap.bindings[p][0]) for p in cap.written & cap.external}
        if (
            type(writes) is not tuple
            or len(writes) != len(expected)
            or {id(t) for t in writes} != expected
        ):
            raise Unsupported(
                "Declare exactly the external tensors written by this graph"
            )

    def replay_async(self, stream=None, *, wait_for=(), writes=()):
        """Enqueue a fixed ATen graph on a native MetalPort queue.

        Declare every external write by tensor identity. For random graphs
        use graph.manual_seed first. Synchronous submission errors restore
        declared tensors and the private generator. Device faults after
        submission cannot be rolled back.

        Pass a tuple of producer events. The returned event orders consumers.
        Output storage is shared across invocations. Before overwriting it,
        order the next replay after any readers on other queues.
        """
        self._check()
        cap = self._capture
        if self._backend != "aten" or cap is None or torch.is_grad_enabled():
            raise Unsupported("Async replay requires an ATen inference capture")
        if cap.guards or cap.bounds:
            raise Unsupported("Async replay cannot perform host checks")
        self._check_writes(cap, writes)
        rng = None
        if cap.random:
            if cap.explicit_generators or cap.generator_slot is None or cap.args[cap.generator_slot] is None:
                raise Unsupported("Seed a graph-private MPS generator before asynchronous replay")
            rng = cap.args[cap.generator_slot]
        queue = _queue(stream)
        if queue is None or type(wait_for) is not tuple:
            raise Unsupported("Expected a native queue and a tuple of producer events")
        for event in wait_for:
            if queue.pool.event(event).marker is None:
                raise Unsupported("Record producer events before replay")
        cap.verify(replay=True)
        previous = self._pending
        if previous is not None and previous.pool is not queue.pool:
            if not previous.marker.done():
                raise Unsupported("Graph is in flight on another stream pool")
            previous = None
        # Hold all captured bindings and Python-visible temporaries through
        # completion, including when the caller immediately drops the graph.
        with queue.select():
            if previous is not None and previous.queue is not queue:
                queue.wait_event(previous)
            for event in wait_for:
                queue.wait_event(event)
            backup = [(t, t.clone()) for t in writes]
            state = rng.get_state() if rng is not None else None
            try:
                cap._execute(synchronize=False)
                marker = queue.record_event()
                completed = queue.record_event()
                queue._pending.append((marker.marker, cap))
                self._pending = marker
                # Return an independent event. Re-recording a public event
                # cannot redirect the graph's private ordering dependency.
                return completed
            except BaseException:
                if rng is not None:
                    rng.set_state(state)
                for t, saved in backup:
                    t.copy_(saved)
                queue.synchronize()
                raise

    def replay(self):
        self._check()
        self._finish_pending()
        if self._capture is None or torch.is_grad_enabled():
            raise Unsupported("Replay requires a captured graph and disabled gradients")
        queue = _queue(None)
        if queue is not None:
            queue.synchronize()
        self._capture.verify(replay=True)
        if self._backend == "aten":
            self._capture.run()
            return
        for src, dst in self._capture.silu_inputs.values():
            torch.ops.aten.silu.out(src, out=dst)
        if self._capture.random and self._seed is None:
            # Give each unseeded replay its own stream without consuming a
            # seed during capture or for an invalid replay.
            seed = int(torch.randint(0, 2**31 - 1, (), device="mps", dtype=torch.int32).item())
            if not _library().seed_graph(self._handle, seed):
                raise Unsupported("Failed to initialize graph RNG")
        torch.mps.synchronize()
        if not _library().replay(self._handle):
            raise Unsupported("MPSGraph replay failed")
        for ptr in self._capture.written:
            torch.autograd.graph.increment_version(self._capture.bindings[ptr][0])

    def reset(self):
        self._check()
        self._finish_pending()
        if self._handle is not None:
            self._dispose()
            self._handle = None
        self._capture = None
        self._pool = None


@contextmanager
def graph(g, pool=None, stream=None, capture_error_mode="global", *, extended=False):
    """Record supported tensor operations without running them during capture."""
    if type(g) is not CUDAGraph or torch.is_grad_enabled() or g._capture is not None:
        raise Unsupported("Use a fresh graph with gradients disabled")
    g._check()
    if capture_error_mode != "global":
        raise Unsupported("Only global capture mode is supported")
    if pool is None:
        pool = graph_pool_handle()
    if type(pool) is not _GraphPool or pool.thread != get_ident():
        raise Unsupported("Foreign graph pool")
    queue = _queue(stream)
    if queue is not None:
        queue.synchronize()
    if g._backend == "aten":
        from .graph_aten import OperatorCapture
        extended = True
        cap = OperatorCapture()
    elif extended:
        from .graph_ops import InferenceCapture
        cap = InferenceCapture()
    else:
        cap = _Capture()
    _active.busy = True
    _active.capture = cap
    try:
        selected = queue.select() if queue is not None and queue.pool.current is not queue else nullcontext()
        with selected, cap:
            yield
        if cap.failed or not cap.written:
            raise Unsupported("Incomplete or empty graph")
        if extended:
            cap.finish()
        cap.verify()
        if g._backend == "aten":
            if g._seed is not None:
                cap.seed(g._seed)
            g._pool = pool
            g._capture = cap
            return
        lib = _library()
        nodes = (_Node * len(cap.nodes))(*cap.nodes)
        handle = lib.compile_graph_v2(nodes, len(nodes), pool.handle)
        if not handle:
            raise Unsupported("MPSGraph rejected capture")
        if cap.random and g._seed is not None:
            if not lib.seed_graph(handle, g._seed):
                lib.dispose(handle)
                raise Unsupported("MPSGraph rejected RNG state")
        g._pool = pool
        g._capture = cap
        g._handle = handle
        g._dispose = weakref.finalize(g, lib.dispose, handle)
    finally:
        _active.capture = None
        _active.busy = False


def cond(predicate, true_fn, false_fn, operands):
    """Record a device-side conditional inside a fixed MPSGraph capture.

    Supply a one-element Boolean MPS tensor and a tuple of tensor operands.
    Both pure functions are traced once. Return fresh tensors with matching
    shapes and dtypes, singly or as a flat tuple. Pass weights as operands. Put any state
    update after the join. Python side effects are never replayed.
    """
    from .graph_ops import InferenceCapture, require

    cap = getattr(_active, "capture", None)
    require(type(cap) is InferenceCapture, "cond requires extended MPSGraph capture")
    try:
        return cap.conditional(predicate, true_fn, false_fn, operands)
    except BaseException:
        cap.failed = True
        raise


def capture(function, *args, **kwargs):
    """Capture a tensor-returning inference call. Only its outputs and state escape.

    Use the returned graph for replay. Output tensors have no value until replay.
    Inputs, parameters and mutable state must keep their allocations.
    """
    return capture_with_backend("mpsgraph", function, *args, **kwargs)


def capture_with_backend(backend, function, /, *args, **kwargs):
    """Capture with either the MPSGraph compiler or a native ATen operator program."""
    return capture_in_pool(None, backend, function, *args, **kwargs)


def capture_in_pool(pool, backend, function, /, *args, **kwargs):
    """Share transient storage between ordered captures. Outputs stay independent."""
    g = CUDAGraph(backend=backend)
    with graph(g, pool=pool, extended=True):
        result = function(*args, **kwargs)
        # The mode is active only during this synchronous context.
        _active.capture.retain(result)
    return g, result


def make_graphed_callables(callables, sample_args, num_warmup_iters=3,
                           allow_unused_input=False, pool=None):
    """Capture fixed-shape tensor calls for inference with guarded ATen export."""
    from .graph_callable import make_graphed_callables as compile_calls
    return compile_calls(callables, sample_args, num_warmup_iters, allow_unused_input, pool)


def replay_transaction():
    """Group calls to DynamicGraph.replay on the capture thread.

    Earlier writes remain visible to later graphs. On failure, roll back
    declared mutable state, replay counts and private and default MPS RNG
    states. Use exclusive access under inference_mode and do not interleave
    unrelated writes or RNG use. Discard results if the transaction fails.
    This synchronous scope does not cover arbitrary Python side effects.
    """
    from .graph_transaction import transaction
    return transaction()


def capture_dynamic(module, args, dynamic_shapes, *, fuse_attention=False, mutable_inputs=(),
                    state_mode="staged", mutable_buffers=(), pool=None):
    """Export one guarded MPS graph for multiple shapes of an eval module.

    Supply tuples of positional tensor inputs and maps from axis to bounded
    torch.export.Dim. Empty maps specify fixed shapes. replay(*new_inputs)
    returns the new result tensors.
    fuse_attention=True requests full fusion. Use "sdpa" to fuse explicit
    attention calls while preserving decomposed matmul and softmax regions,
    including in branches and loop bodies. Use "scores" for pointwise
    score fusion with native softmax and matrix multiplication. "auto"
    applies the same score pass but also accepts graphs without a match.
    Both keep native SDPA. Inspect fusions and native_sdpa_sites on the graph.
    graph.manual_seed(seed) opts into an isolated default MPS generator
    sequence that advances on successful replay. Exclude concurrent MPS
    random draws when using this option.
    Use mutable_buffers=("cache.keys", "cache.values") for registered
    buffers updated in place. Keep their shapes and storage fixed and pass
    only ordinary inputs to replay. These captures also allow static shapes.
    A tuple of mutable input positions opts into staged state updates. The
    caller owns disjoint buffers. Returned views refer to the staged results.
    For exclusive buffers, state_mode="journal" updates in place and
    restores affected rows or supported views on replay errors. Cache aliases in
    the returned result are copied. No concurrent access is allowed.
    Pass pool=graph_pool_handle() to reuse staging buffers across serial
    calls. Outputs aliasing a staged buffer take ownership of that buffer.
    """
    from .graph_dynamic import DynamicGraph
    return DynamicGraph(module, args, dynamic_shapes, fuse_attention, mutable_inputs, state_mode, mutable_buffers, pool)


def capture_decoder(model, capacity, *, max_batch=1, mixed_lengths=False, grouped=False):
    """Capture a shape-aligned FP32 or BF16 decoder on MPS.

    Requires a supported full-attention Transformers causal LM in eval mode
    and torch.inference_mode(). Call prefill(ids) then step(next_token).
    FP32 handles one sequence. For BF16, set max_batch for equally long,
    unpadded sequences. Each call returns [batch, vocab] logits. Capture
    calibrates matrix operations. Replay refreshes the cache at observed
    rounding changes.
    Set mixed_lengths=True for independent FP32 or BF16 rows. Pass
    attention_mask to prefill and optionally active_mask to step. These
    rows reuse the same graphs serially. Optional grouped=True batches rows
    of equal length during BF16 steps on the tested 2.14 build. Validate
    numerics and cost on the intended configuration before opting in.
    """
    if type(grouped) is not bool or (grouped and not mixed_lengths):
        raise Unsupported("Grouping requires mixed_lengths=True")
    if type(mixed_lengths) is not bool:
        raise Unsupported("Expected a boolean mixed_lengths setting")
    if mixed_lengths:
        from .mixed_replay import MixedDecoder
        return MixedDecoder(model, capacity, max_batch, grouped=grouped)
    from .causal_replay import CausalReplay

    return CausalReplay(model, capacity, max_batch)
