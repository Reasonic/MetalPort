"""Opt-in factory placement for a deterministic, already-loaded MPS forward."""
import math
from statistics import median

import torch

from .tuning import select


def _signature(args):
    return tuple((t.device, t.dtype, tuple(t.shape), tuple(t.stride()), t.storage_offset())
                 for t in args)


def _eligible(args):
    return bool(args) and all(type(t) is torch.Tensor and t.device.type == "mps"
                              and t.layout == torch.strided and not t.requires_grad for t in args)


def _same_bytes(_, ref, out):
    if ref.stride() != out.stride():
        return False
    a = ref.detach().cpu().contiguous().reshape(-1)
    b = out.detach().cpu().contiguous().reshape(-1)
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _wins(report, minimum):
    if report["selected"] != "mps":
        return False
    rows = report["results"]
    for base, trial in zip(rows["default"]["warm_ms"], rows["mps"]["warm_ms"]):
        if median(base) < minimum * median(trial):
            return False
        if sum(a > b for a, b in zip(base, trial)) <= len(base) // 2:
            return False
    return True


def tune_factories(forward, examples, *, repeats=6, min_speedup=1.03):
    """Return (callable, report) for a pure FP32 or reduced precision inference step.

    Supply representative tuples of positional MPS tensors. Call in inference mode
    with fixed weights, settings and precision. The result must be one floating
    tensor. Both paths run repeatedly during calibration. Do not pass stateful
    decoders, random sampling, code with side effects or input-dependent devices.
    Recalibrate after changing models, settings or execution environments.
    """
    if not torch.is_inference_mode_enabled():
        raise RuntimeError("Calibrate inside torch.inference_mode()")
    cases = tuple(examples)
    if not cases or not all(isinstance(c, tuple) and _eligible(c) for c in cases):
        raise ValueError("Expected example tuples of strided MPS tensors without gradients")
    if repeats < 3 or not math.isfinite(min_speedup) or min_speedup < 1:
        raise ValueError("Use at least three repeats and a minimum speedup of at least one")
    signatures = frozenset(_signature(c) for c in cases)
    autocast = (torch.is_autocast_enabled("mps"), torch.get_autocast_dtype("mps"))

    def placed(args):
        with torch.device("mps"):
            return forward(*args)

    class Incompatible(Exception):
        pass

    def try_placement(args):
        try:
            return placed(args)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise Incompatible(type(exc).__name__) from exc

    try:
        report = select({"default": lambda c: forward(*c), "mps": try_placement},
                        cases, "mps", reference="default", max_relative_l2=0, max_abs=0,
                        accept=_same_bytes, repeats=repeats, min_speedup=min_speedup)
    except Incompatible as exc:
        return forward, {"selected": "default", "rejected": str(exc)}
    if not _wins(report, min_speedup):
        if report["selected"] == "mps":
            report["rejected"] = "inconsistent speedup"
            report["selected"] = "default"
        return forward, report

    def run(*args, **kwargs):
        if (kwargs or not torch.is_inference_mode_enabled() or not _eligible(args)
                or _signature(args) not in signatures
                or autocast != (torch.is_autocast_enabled("mps"), torch.get_autocast_dtype("mps"))):
            return forward(*args, **kwargs)
        try:
            return placed(args)
        except (RuntimeError, TypeError, ValueError):
            return forward(*args)

    return run, report
