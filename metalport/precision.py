"""Explicit reduced precision regions for inference. Configure a fresh eval model."""
from dataclasses import dataclass
from functools import partial
import torch


@dataclass(frozen=True)
class Region:
    path: str
    compute: torch.dtype = torch.float16
    output: torch.dtype = torch.float32


def _enter(module, args, *, dtype):
    if module.training or torch.is_grad_enabled():
        raise RuntimeError("Precision regions require evaluation and inference mode")
    if len(args) != 1 or not isinstance(args[0], torch.Tensor) or not args[0].is_floating_point():
        raise TypeError("Expected one positional floating tensor")
    return (args[0].to(dtype),)


def _leave(module, args, value, *, dtype):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError("Expected one floating tensor output")
    return value.to(dtype)


def apply_regions(model, regions):
    """In-place, once per model. Preserve state dict keys and reject shared state.

    Boundaries accept one floating tensor and return one floating tensor. Other
    inputs, recurrence and normalization outside the named paths are untouched.
    """
    regions = tuple(regions)
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if any(m.training for m in model.modules()):
        raise ValueError("Call eval() first")
    modules = dict(model.named_modules(remove_duplicate=False))
    selected = set()
    for r in regions:
        if r.path not in modules or r.compute not in supported or r.output not in supported:
            raise ValueError(f"Invalid precision region {r}")
        selected.add(r.path)
    if len(selected) != len(regions):
        raise ValueError("Duplicate region")
    owners = {}
    for path, module in modules.items():
        if getattr(module, "_metalport_region", False):
            raise ValueError("Configure regions once on a fresh model")
        matches = [s for s in selected if not s or path == s or path.startswith(s + ".")]
        if len(matches) > 1:
            raise ValueError("Nested regions are ambiguous")
        owner = matches[0] if matches else None
        for obj in (module, *module.parameters(recurse=False), *module.buffers(recurse=False)):
            if owners.setdefault(id(obj), owner) != owner:
                raise ValueError("A module or tensor is shared across precision boundaries")
    for r in regions:
        module = modules[r.path].to(dtype=r.compute)
        module.register_forward_pre_hook(partial(_enter, dtype=r.compute))
        module.register_forward_hook(partial(_leave, dtype=r.output))
        module._metalport_region = True
    return model
