"""Bounded inference capture using an actual MPSGraph executable.

Only fixed, disjoint PyTorch MPS allocations are bound. Replay is synchronous
and does not invoke the original Python function or dispatch ATen operators.
"""
from contextlib import contextmanager
import ctypes as C
from functools import lru_cache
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


class _Node(C.Structure):
    _fields_ = [(k, C.c_int) for k in ("op", "left", "right", "ndim", "item", "bf16")] + [
        ("dims", C.c_int * 4), ("ptr", C.c_void_p), ("third", C.c_int), ("scalar", C.c_float)]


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
    lib.compile_graph.argtypes = [C.POINTER(_Node), C.c_int]
    lib.compile_graph.restype = C.c_void_p
    lib.replay.argtypes = [C.c_void_p]
    lib.replay.restype = C.c_bool
    lib.dispose.argtypes = [C.c_void_p]
    lib.dispose.restype = None
    return lib


def _metadata(t):
    if (type(t) not in (torch.Tensor, torch.nn.Parameter) or t.device.type != "mps"
            or (t.requires_grad and type(t) is not torch.nn.Parameter) or t.layout != torch.strided or t.is_neg() or t.is_conj()
            or t.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not 1 <= t.ndim <= 4
            or not t.is_contiguous() or t.storage_offset() or t._base is not None
            or not 0 < t.numel() < 2**29):
        raise Unsupported("Graphs require contiguous, non-view MPS float tensors without gradients")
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

    def register(self, t):
        meta = _metadata(t)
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
        self.nodes.append(_Node(op, a, b, t.ndim, t.element_size(),
                                t.dtype == torch.bfloat16, (C.c_int * 4)(*t.shape), ptr))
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
                                    original.dtype == torch.bfloat16, (C.c_int * 4)(*shape), None))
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
        self.register(x)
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
        a = self.node(x)
        out = x if name.split(".")[1].endswith("_") else torch.empty(shape, dtype=x.dtype, device=x.device)
        self.node(out, op, a, b)
        return out

    def verify(self):
        for view, t, shape, stride in self.transposed.values():
            if (tuple(view.shape) != shape or view.stride() != stride or view.storage_offset()
                    or view.data_ptr() != t.data_ptr()):
                raise Unsupported("Transposed graph storage changed")
        for t, expected in self.bindings.values():
            if _metadata(t) != expected:
                raise Unsupported("Graph storage or metadata changed")


class CUDAGraph:
    def __init__(self):
        self._capture = None
        self._handle = None
        self._thread = get_ident()

    def _check(self):
        if get_ident() != self._thread or getattr(_active, "busy", False):
            raise Unsupported("Nested or cross-thread graph use")

    def replay(self):
        self._check()
        if self._handle is None or torch.is_grad_enabled():
            raise Unsupported("Replay requires a captured graph and disabled gradients")
        self._capture.verify()
        torch.mps.synchronize()
        if not _library().replay(self._handle):
            raise Unsupported("MPSGraph replay failed")
        for ptr in self._capture.written:
            torch.autograd.graph.increment_version(self._capture.bindings[ptr][0])

    def reset(self):
        self._check()
        if self._handle is not None:
            self._dispose()
            self._handle = None
        self._capture = None


@contextmanager
def graph(g):
    """Record supported tensor operations without running them during capture."""
    if type(g) is not CUDAGraph or torch.is_grad_enabled() or g._capture is not None:
        raise Unsupported("Use a fresh graph with gradients disabled")
    g._check()
    lib = _library()
    cap = _Capture()
    _active.busy = True
    try:
        with cap:
            yield
        if cap.failed or not cap.written:
            raise Unsupported("Incomplete or empty graph")
        cap.verify()
        nodes = (_Node * len(cap.nodes))(*cap.nodes)
        handle = lib.compile_graph(nodes, len(nodes))
        if not handle:
            raise Unsupported("MPSGraph rejected capture")
        g._capture = cap
        g._handle = handle
        g._dispose = weakref.finalize(g, lib.dispose, handle)
    finally:
        _active.busy = False
