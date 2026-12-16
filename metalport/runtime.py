"""Explicit adapters. No mutation of PyTorch or of the imported model's globals."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import os
import statistics
from time import perf_counter
import torch


class Unsupported(NotImplementedError):
    """The requested mode is outside an adapter's supported contract."""


@dataclass(frozen=True)
class Adapter:
    name: str
    run: object


_active = ContextVar("metalport_session", default=None)


def synchronizer(device):
    dev = torch.device(device)
    if dev.type == "mps":
        return torch.mps.synchronize
    if dev.type == "cuda":
        return lambda: torch.cuda.synchronize(dev)
    if dev.type == "cpu":
        return lambda: None
    raise ValueError("Expected cpu, mps or cuda")


@contextmanager
def session(device, overrides=None, *, choices=None, _training=False):
    """Enforce one device at adapter boundaries and count the selected implementations."""
    dev = torch.device(device)
    if dev.type == "mps":
        if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Start Python with PYTORCH_ENABLE_MPS_FALLBACK=0")
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable. Check arm64 PyTorch and GPU access.")
    elif dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. A CUDA build of PyTorch and NVIDIA GPU are required")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if dev.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {dev.index} does not exist")
    elif dev.type != "cpu":
        raise ValueError("Expected cpu, mps or cuda")
    counts = Counter()
    token = _active.set((dev, dict(overrides or {}), counts, choices))
    try:
        with (torch.enable_grad() if _training else torch.inference_mode()):
            yield counts
    finally:
        _active.reset(token)


def check_inference(op, first):
    """Enforce the session boundary for single- and multiple-output operations."""
    if torch.is_grad_enabled():
        raise Unsupported("Inference only. Use metalport.runtime.session or torch.inference_mode()")
    state = _active.get()
    if state:
        dev = state[0]
        if first.device.type != dev.type or (dev.index is not None and dev != first.device):
            raise RuntimeError(f"{op} expected {dev}, got {first.device}")
    return state


def dispatch(op, default, first, *args, output_shape=None):
    state = check_inference(op, first)
    selected = default
    if state:
        dev, overrides, counts, choices = state
        selected = overrides.get(op, default)
        if choices is not None and dev.type == "mps" and op not in overrides:
            selected = choices.choose(op, default, (first, *args))
    out = selected.run(first, *args)
    expected = first.shape if output_shape is None else tuple(output_shape)
    if not isinstance(out, torch.Tensor) or (out.shape, out.dtype, out.device) != (
            expected, first.dtype, first.device):
        raise RuntimeError(f"Invalid output contract for {op}/{selected.name}")
    if state:
        counts[f"{op}/{selected.name}"] += 1
    return out


def benchmark(fn, device, repeats=10, overrides=None):
    """fn is a zero-argument closure over preloaded weights and resident inputs."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    dev = torch.device(device)
    sync = synchronizer(dev)
    with session(dev, overrides) as counts:
        times = []
        sync()
        for _ in range(repeats + 1):
            t = perf_counter()
            y = fn()
            sync()
            times.append(1000 * (perf_counter() - t))
            if not isinstance(y, torch.Tensor) or y.device.type != dev.type:
                raise RuntimeError("Benchmark closure must return a tensor on the selected device")
        if not y.isfinite().all().item():
            raise ValueError("Nonfinite output")
        warm = times[1:]
        return y, dict(first_ms=times[0], median_ms=statistics.median(warm),
                       p95_ms=sorted(warm)[math.ceil(.95 * repeats)-1],
                       warm_ms=warm, calls=dict(counts))


def record(operation):
    """Count a completed operation with multiple outputs or an in-place state update."""
    active = _active.get()
    if active is not None:
        active[2][operation] += 1
