"""Untimed eager execution diagnostics. Uses version-sensitive PyTorch dispatch hooks."""
from collections import Counter
from itertools import chain
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


def tensors(tree):
    return [x for x in tree_leaves(tree) if isinstance(x, torch.Tensor)]


class Trace(TorchDispatchMode):
    """Count visible operations and potential device transfers without reading tensor data."""

    def __init__(self):
        super().__init__()
        self.ops = Counter()
        self.crossings = Counter()
        self.scalar_reads = Counter()
        self.failed = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        inputs = tensors((args, kwargs))
        try:
            value = func(*args, **(kwargs or {}))
        except Exception:
            self.failed[name] += 1
            raise
        outputs = tensors(value)
        devices = {t.device.type for t in chain(inputs, outputs)}
        self.ops[",".join(sorted(devices)) or "other", name] += 1
        if len(devices) > 1:
            src = ",".join(sorted({t.device.type for t in inputs}))
            dst = ",".join(sorted({t.device.type for t in outputs}))
            self.crossings[f"{name} {src} -> {dst}"] += 1
        if "_local_scalar_dense" in name and "mps" in devices:
            self.scalar_reads[name] += 1
        return value

    def report(self):
        grouped = {}
        for (devices, name), count in self.ops.items():
            grouped.setdefault(devices, {})[name] = count
        return {"ops": grouped, "mixed_device_calls": dict(self.crossings),
                "gpu_scalar_reads": dict(self.scalar_reads), "failures": dict(self.failed)}
