"""Single-device PyTorch inference. No process-wide changes to Torch functions."""
from contextlib import ExitStack
from contextvars import ContextVar
import re

import torch
from torch.overrides import TorchFunctionMode

from .runtime import Unsupported, session

_active = ContextVar("metalport_placement", default=None)
_TENSOR_CUDA = torch.Tensor.cuda
_TENSOR_TO = torch.Tensor.to
_PARSE_TO = torch._C._nn._parse_to
_DEVICE = torch.device
_CUDA_INDEX = re.compile(r"cuda:[0-9]+").fullmatch


def _cuda(value):
    if isinstance(value, str):
        return value == "cuda" or _CUDA_INDEX(value) is not None
    return type(value) is int or (isinstance(value, _DEVICE) and value.type == "cuda")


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
        # Most operators have neither a device argument nor keyword arguments.
        # Skip all device parsing and avoid building an empty keyword dictionary.
        if func is not _TENSOR_TO and func is not _TENSOR_CUDA and func is not _DEVICE and func is not _PARSE_TO:
            if not kwargs:
                return func(*args)
            if "device" not in kwargs:
                return func(*args, **kwargs)
        kwargs = kwargs or {}
        if func is _TENSOR_CUDA:
            return self.move(*args, **kwargs)
        if func is _DEVICE:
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
        if func is _TENSOR_TO or func is _PARSE_TO:
            i = 1 if func is _TENSOR_TO else 0
            if len(args) > i and _cuda(args[i]):
                _check(args[i])
                args = (*args[:i], self.target, *args[i+1:])
                self.counts["to"] += 1
        return func(*args, **kwargs)


class Compatibility:
    """A handle that is active immediately and can also be used with 'with'."""
    def __init__(self, device, root, placement="dynamic", *, tune_metal=False):
        if device not in ("cpu", "mps"):
            raise ValueError("Choose mps or cpu")
        if placement not in ("dynamic", "source"):
            raise ValueError("Choose dynamic or source placement")
        if placement == "source" and root is None:
            raise ValueError("Source placement requires a project root")
        if _active.get() is not None:
            raise RuntimeError("MetalPort is already enabled in this context")
        self.device = device
        self.placement = placement
        self.files = {}
        self.choices = None
        if tune_metal:
            if device != "mps":
                raise ValueError("Metal tuning requires the mps device")
            from .metal_candidates import MetalChoices
            self.choices = MetalChoices()
        with ExitStack() as stack:
            self.counts = stack.enter_context(session(device, choices=self.choices))
            self.mode = Placement(device, self.counts)
            if placement == "dynamic":
                stack.enter_context(self.mode)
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

    def grid_sample(self, input, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
        if (self.device == "mps" and input.device.type == "mps" and input.ndim == 4
                and mode == "bilinear" and padding_mode == "border" and align_corners is True):
            from .warp import sample_flow
            self.counts["grid_sample/border"] += 1
            return sample_flow(input, grid, padding_mode)
        return torch.nn.functional.grid_sample(input, grid, mode, padding_mode, align_corners)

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


def place(fn, /, *args, **kwargs):
    """Activate the PyTorch mode only for a candidate call in transformed code."""
    active = _active.get()
    if active is None or active.placement != "source":
        return fn(*args, **kwargs)
    # Only TorchFunctionMode decides which operations to redirect. In particular
    # passing device="cuda" to an unrelated library must not change its arguments.
    with active.mode:
        return fn(*args, **kwargs)


def place_keyword(fn, /, *args, **kwargs):
    # In particular, do not activate a mode across model(**batch) when the
    # unpacked arguments don't request a device.
    if "device" not in kwargs or not _cuda(kwargs["device"]):
        return fn(*args, **kwargs)
    return place(fn, *args, **kwargs)


def route(fn):
    """Only redirect actual Torch callables, even if a project name was rebound."""
    active = _active.get()
    if active is not None:
        if fn is torch.load:
            return active.load
        if fn is torch.nn.functional.grid_sample:
            return active.grid_sample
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
