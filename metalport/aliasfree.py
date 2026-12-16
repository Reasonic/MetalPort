"""Inference adapter for 2x filtered Snake activations with 12-tap filters."""
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from .runtime import Adapter, Unsupported, dispatch


def load():
    """The reviewed extension exposes a single forward method."""
    return sys.modules[__name__]


def _reference(x, up, down, alpha, beta):
    c = x.shape[1]
    seq = F.pad(x, (5, 5), mode="replicate")
    seq = 2 * F.conv_transpose1d(seq, up.expand(c, 1, 12), stride=2, groups=c)[..., 15:-15]
    wave = torch.sin(seq * alpha.exp()[:, None])
    seq = seq + wave.square() / (beta.exp()[:, None] + 1e-9)
    return F.conv1d(F.pad(seq, (5, 6), mode="replicate"), down.expand(c, 1, 12), stride=2, groups=c)


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _metal(x, up, down, alpha, beta):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    args = [t.contiguous() if not t.storage_offset() else t.clone(memory_format=torch.contiguous_format)
            for t in (x, up, down, alpha, beta)]
    _library().alias_free(out, *args, x.shape[-1], x.shape[1], threads=x.numel())
    return out


def forward(x, up, down, alpha, beta):
    if (x.ndim != 3 or min(x.shape) < 1 or x.numel() >= 2**30 - 16
            or up.shape != (1, 1, 12) or down.shape != up.shape
            or alpha.shape != (x.shape[1],) or beta.shape != alpha.shape
            or x.device.type not in ("cpu", "mps")
            or any(t.device != x.device or t.dtype != torch.float32 for t in (x, up, down, alpha, beta))):
        raise Unsupported("Expected FP32 BCT, two 12-tap filters and log-scale vectors on one device")
    op = Adapter("metal", _metal) if x.is_mps else Adapter("torch", _reference)
    return dispatch("alias_free", op, x, up, down, alpha, beta)
