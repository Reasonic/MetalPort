"""Single-device PyTorch inference. No process-wide changes to Torch functions."""
from contextlib import ExitStack
from contextvars import ContextVar
import re

import torch
from torch.overrides import TorchFunctionMode

from .runtime import Unsupported, session

_active = ContextVar("metalport_placement", default=None)


def _cuda(value):
    return (isinstance(value, torch.device) and value.type == "cuda" or
            isinstance(value, str) and re.fullmatch(r"cuda(?::[0-9]+)?", value) is not None or
            type(value) is int)


def _check(value):
    if value is None:
        return
    if not _cuda(value) or str(value) not in {"cuda", "cuda:0", "0"}:
        raise Unsupported(f"Only CUDA device 0 can be redirected, got {value!r}")


class Placement(TorchFunctionMode):
    def __init__(self, device, counts):
        self.target = torch.device(device)
        self.counts = counts

    def move(self, tensor, device=None, non_blocking=False, *, memory_format=torch.preserve_format):
        # torch.device("cuda") may already have been redirected by this mode.
        if not (isinstance(device, torch.device) and device == self.target):
            _check(device)
        self.counts["tensor.cuda"] += 1
        return tensor.to(self.target, non_blocking=non_blocking, memory_format=memory_format)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.cuda:
            return self.move(*args, **kwargs)
        if func is torch.device:
            value = args[0] if args else kwargs.get("type")
            if _cuda(value):
                _check(value)
                index = args[1] if len(args) > 1 else kwargs.get("index")
                if index not in (None, 0):
                    raise Unsupported(f"Only CUDA device 0 can be redirected, got index {index}")
                self.counts["torch.device"] += 1
                return self.target
        if "device" in kwargs and _cuda(kwargs["device"]):
            _check(kwargs["device"])
            kwargs = {**kwargs, "device": self.target}
            self.counts["device_kwarg"] += 1
        if func is torch.Tensor.to or func is torch._C._nn._parse_to:
            i = 1 if func is torch.Tensor.to else 0
            if len(args) > i and _cuda(args[i]):
                _check(args[i])
                args = (*args[:i], self.target, *args[i+1:])
                self.counts["to"] += 1
        return func(*args, **kwargs)


class Compatibility:
    """A handle that is active immediately and can also be used with 'with'."""
    def __init__(self, device, root):
        if device not in ("cpu", "mps"):
            raise ValueError("Choose mps or cpu")
        if _active.get() is not None:
            raise RuntimeError("MetalPort is already enabled in this context")
        self.device = device
        self.files = {}
        with ExitStack() as stack:
            self.counts = stack.enter_context(session(device))
            stack.enter_context(Placement(device, self.counts))
            token = _active.set(self)
            stack.callback(_active.reset, token)
            if root is not None:
                from .compat import local_sources
                stack.enter_context(local_sources(root, self))
            self._stack = stack.pop_all()

    def __enter__(self):
        return self

    def close(self):
        self._stack.close()

    def __exit__(self, *exc):
        self.close()

    def load(self, f, map_location=None, *args, **kwargs):
        self.counts["load"] += 1
        return torch.load(f, self.locations(map_location), *args, **kwargs)

    def hub_load(self, url, model_dir=None, map_location=None, *args, **kwargs):
        self.counts["hub_load"] += 1
        return torch.hub.load_state_dict_from_url(
            url, model_dir, self.locations(map_location), *args, **kwargs)

    def locations(self, map_location):
        # Keep CPU tags, custom callables and the caller's weights_only policy.
        if map_location is None:
            map_location = {"cuda": self.device, "cuda:0": self.device}
        elif isinstance(map_location, dict):
            map_location = {k: self.remap(v) for k, v in map_location.items()}
        else:
            map_location = self.remap(map_location)
        return map_location

    def remap(self, location):
        if _cuda(location):
            _check(location)
            return self.device
        return location

    def synchronize(self, device=None):
        if str(device) != self.device:
            _check(device)
        self.counts["synchronize"] += 1
        if self.device == "mps":
            torch.mps.synchronize()

    def empty_cache(self):
        self.counts["empty_cache"] += 1
        if self.device == "mps":
            torch.mps.empty_cache()

    def cuda_seed(self, seed):
        self.counts["cuda_seed"] += 1
        if self.device == "mps":
            torch.mps.manual_seed(seed)
        else:
            torch.default_generator.manual_seed(int(seed))

    def autocast(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        if device_type == "cuda":
            device_type = self.device
            if dtype is None:
                dtype = torch.float16
            if enabled and dtype not in (torch.float16, torch.bfloat16):
                raise Unsupported("CUDA autocast requires float16 or bfloat16")
            self.counts[f"autocast/{device_type}"] += 1
        return torch.autocast(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    def cuda_autocast(self, enabled=True, dtype=torch.float16, cache_enabled=True):
        return self.autocast("cuda", dtype, enabled, cache_enabled)


def disable():
    active = _active.get()
    if active is not None:
        active.close()


def route(fn):
    """Only redirect actual Torch callables, even if a project name was rebound."""
    active = _active.get()
    if active is not None:
        if fn is torch.load:
            return active.load
        if fn is torch.hub.load_state_dict_from_url:
            return active.hub_load
        if fn is torch.cuda.synchronize:
            return active.synchronize
        if fn is torch.cuda.empty_cache:
            return active.empty_cache
        if fn is torch.cuda.manual_seed or fn is torch.cuda.manual_seed_all:
            return active.cuda_seed
        if fn is torch.autocast or fn is torch.amp.autocast:
            return active.autocast
        if fn is torch.cuda.amp.autocast:
            return active.cuda_autocast
    return fn


def select_device(probe, accelerator, fallback):
    active = _active.get()
    if active is not None and probe is torch.cuda.is_available:
        active.counts["device_choice"] += 1
        return active.device
    return accelerator if probe() else fallback
