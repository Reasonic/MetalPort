"""Opt-in MPS candidates. Importing this module does not touch a GPU."""
from functools import lru_cache
from math import prod
from pathlib import Path

import torch

from .runtime import Adapter, Unsupported
from .spatial import _base
from .tuning import select


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_name("motion.metal").read_text())


def _check(shape, *inputs):
    if prod(shape) >= 2**31 or any(t.numel() >= 2**31 for t in inputs):
        raise Unsupported("Metal motion indices must fit int32")
    if any(t.device.type != "mps" or t.dtype != torch.float32 for t in inputs):
        raise Unsupported("Metal motion kernels require MPS FP32")


def _correlation(a, b, radius, stride, dilation):
    n, c, h, w = a.shape
    shape = n, (2*radius+1)**2, (h-1)//stride+1, (w-1)//stride+1
    _check(shape, a, b)
    if max(stride, dilation, radius*dilation + max(h,w)) >= 2**31:
        raise Unsupported("Metal displacement exceeds int32")
    out = a.new_empty(shape)
    _library().correlation_nchw(out, _base(a), _base(b), c, h, w,
                                radius, stride, dilation, threads=out.numel())
    return out


def _separable(image, vertical, horizontal):
    n, c = image.shape[:2]
    _, kh, h, w = vertical.shape
    kw = horizontal.shape[1]
    shape = n, c, h, w
    _check(shape, image, vertical, horizontal)
    out = image.new_empty(shape)
    _library().separable_nchw(out, _base(image), _base(vertical), _base(horizontal),
                             c, h, w, kh, kw, threads=out.numel())
    return out


@lru_cache(maxsize=1)
def _attention_provider():
    # Optional and explicit. Never install anything or change the Torch build.
    version = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 14):
        raise Unsupported("flash-attn-mps requires PyTorch 2.14 or newer")
    from flash_attn_mps import flash_attn_func
    return flash_attn_func


def _attention(q,k,v,scale,causal):
    if q.shape != k.shape or q.dtype != torch.float16 or scale is not None:
        raise Unsupported("Provider trial limited to equal-length FP16 and standard scale")
    return _attention_provider()(q,k,v,causal=causal).contiguous()


_CANDIDATES = {
    "cost_volume": Adapter("metal",_correlation),
    "adaptive_separable": Adapter("metal",_separable),
    "flash_attn_func": Adapter("flash_attn_mps",_attention),
}


def _signature(x):
    if torch.is_tensor(x):
        return (str(x.device),str(x.dtype),tuple(x.shape),tuple(x.stride()),bool(x.storage_offset()))
    return x


class MetalChoices:
    """Cache decisions, never live activations. Only used inside one inference scope."""
    def __init__(self, limit=32):
        self.cache = {}
        self.reports = []
        self.limit = limit

    def choose(self, op, default, inputs):
        candidate = _CANDIDATES.get(op)
        if candidate is None:
            return default
        key = (op, default.name, tuple(map(_signature,inputs)))
        if key in self.cache:
            return self.cache[key]
        if len(self.cache) >= self.limit:
            return default
        selected = default
        record = dict(op=op, signature=key[-1], reference=default.name, candidate=candidate.name)
        try:
            # Compile or reject unsupported inputs before timing the reference.
            probe = candidate.run(*inputs)
            if not torch.is_tensor(probe) or probe.device != inputs[0].device:
                raise Unsupported("Candidate returned on the wrong device")
            del probe
            fp16 = inputs[0].dtype == torch.float16
            report = select({default.name: lambda xs: default.run(*xs),
                             candidate.name: lambda xs: candidate.run(*xs)},
                            [inputs], inputs[0].device, reference=default.name,
                            max_abs=0.002 if fp16 else 2e-5,
                            max_relative_l2=0.001 if fp16 else 1e-5,
                            repeats=6, min_speedup=1.05)
            record["trial"] = report
            if report["selected"] == candidate.name:
                selected = candidate
        except (ImportError, RuntimeError, NotImplementedError, ValueError, TypeError, OSError) as error:
            record["rejected"] = f"{type(error).__name__}: {str(error)[:240]}"
        self.cache[key] = selected
        record["selected"] = selected.name
        self.reports.append(record)
        return selected
