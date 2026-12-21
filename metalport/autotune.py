"""Process-local, exact-output selection for read-only inference kernels.

Store only implementation names, structural signatures and timing summaries.
Never retain model inputs or use a tuning file from another machine.
"""

import math
import os
from statistics import median
from threading import Lock
from time import perf_counter_ns

_LIMIT = 64
_ROUNDS = 10
_cache = {}
_lock = Lock()
_ERRORS = (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError)


def enabled():
    return os.getenv("METALPORT_AUTOTUNE", "1") != "0"


def _race(runs, sync, equal, burst=1):
    """The first entry is the established implementation, including on ties."""
    default = next(iter(runs))
    result = dict(selected=default, rejected={}, median_ms={})
    expected = runs[default]()
    sync()
    if not equal(expected, expected):
        result["rejected"][default] = "nonfinite reference"
        return result
    timings = {default: []}
    for name in list(runs)[1:]:
        try:
            if equal(expected, runs[name]()):
                timings[name] = []
            else:
                result["rejected"][name] = "output mismatch"
        except _ERRORS as error:
            result["rejected"][name] = type(error).__name__
    if len(timings) < 2:
        return result
    sync()
    for i in range(_ROUNDS):
        for name in timings if i % 2 == 0 else reversed(timings):
            start = perf_counter_ns()
            for _ in range(burst):
                output = runs[name]()
            sync()
            elapsed = (perf_counter_ns() - start) / (1e6 * burst)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Invalid timing")
            timings[name].append(elapsed)
            # A fast but intermittent mismatch also disqualifies a variant.
            # The comparison is outside the timer and consumes the actual result.
            if not equal(expected, output):
                result["rejected"][name] = "unstable output"
                if name == default:
                    return result
            del output
    times = result["median_ms"] = {k: median(v) for k, v in timings.items()}
    for name in sorted(timings, key=times.get):
        if name == default or times[name] * 1.05 > times[default]:
            break
        if name in result["rejected"]:
            continue
        # Require a stable lead across both orderings. Recheck after timing.
        paired = zip(timings[name], timings[default])
        if sum(a < b for a, b in paired) >= 8:
            if equal(expected, runs[name]()):
                result["selected"] = name
                break
            result["rejected"][name] = "unstable output"
    return result


def select(family, signature, runs, sync, equal, *, confirm=None):
    default = next(iter(runs))
    if not enabled() or len(runs) < 2:
        return default
    key = (family, signature, tuple(runs))
    if key in _cache:
        return _cache[key]["selected"]
    # Never wait for another thread's GPU or recursively tune a probe.
    if len(_cache) >= _LIMIT or not _lock.acquire(blocking=False):
        return default
    try:
        if key not in _cache:
            try:
                # Short inference kernels normally run back to back. Amortize
                # queue fences without retaining full batches of activations.
                burst = {
                    "decode_norm": 16,
                    "decode_rotary": 16,
                    "gqa_heads": 3,
                    "gqa_backend": 3,
                    "packed_threads": 4,
                }.get(family, 1)
                result = _race(runs, sync, equal, burst)
                winner = result["selected"]
                if winner != default and confirm is not None and not confirm(winner):
                    result["rejected"][winner] = "independent input mismatch"
                    result["selected"] = default
                _cache[key] = result
            except _ERRORS as error:
                _cache[key] = dict(
                    selected=default,
                    rejected={"trial": type(error).__name__},
                    median_ms={},
                )
        return _cache[key]["selected"]
    finally:
        _lock.release()


def reports():
    return [
        dict(family=family, signature=signature, reference=names[0], **row)
        for (family, signature, names), row in _cache.copy().items()
    ]


def torch_exact(a, b):
    import torch

    return (
        type(a) is type(b) is torch.Tensor
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
        and bool(a.isfinite().all().item())
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def safe_to_probe():
    from .graph import is_current_stream_capturing
    from .placement import _active

    state = _active.get()
    return (
        not is_current_stream_capturing()
        and getattr(state, "_pool", None) is None
        and not getattr(state, "training", False)
    )


def mps_ready():
    return enabled() and safe_to_probe()
