"""Experimental compensated FP32 sum of squares for MPS inference."""

from functools import lru_cache
import math

import torch
from torch.overrides import TorchFunctionMode

from .runtime import record


@lru_cache(maxsize=1)
def _kernel():
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;
        // Error-free addition of two finite FP32 terms without reassociation.
        inline float2 accumulate(float2 a, float b) {
            volatile float s = a.x + b;
            volatile float z = s - a.x;
            volatile float u = s - z;
            volatile float da = a.x - u;
            volatile float db = b - z;
            return float2(s, a.y + (da + db));
        }

        kernel void energy(device float* result, device const float* x, constant int &width,
                           uint row [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
            float2 s = 0;
            for (uint col = lane; col < width; col += 32) {
                volatile float v = x[row*width + col];
                volatile float square = v * v;
                s = accumulate(s, square);
            }
            for (ushort j = 16; j > 0; j /= 2) {
                float2 other = simd_shuffle_down(s, j);
                s = accumulate(s, other.x);
                s.y += other.y;
            }
            if (lane == 0) result[row] = isinf(s.x) ? s.x : s.x + s.y;
        }
    """).energy


def _energy(x):
    out = x.new_empty((*x.shape[:-1], 1))
    _kernel()(out, x, x.size(-1), threads=32 * out.numel(), group_size=32)
    return out


def _try_norm(input, normalized_shape, weight=None, eps=None):
    x = input
    if (
        torch.is_grad_enabled()
        or torch.is_autocast_enabled("mps")
        or type(x) is not torch.Tensor
        or not x.is_mps
        or x.dtype != torch.float32
        or x.layout != torch.strided
        or not x.ndim
        or x.is_neg()
        or not 0 < x.numel() < 2**30
        or not 32 <= x.size(-1) <= 32768
        or not isinstance(normalized_shape, (list, tuple))
        or tuple(normalized_shape) != (x.size(-1),)
        or type(eps) is not float
        or not math.isfinite(eps)
        or not 0 < eps < 1
        or type(weight) not in (torch.Tensor, torch.nn.Parameter)
        or weight.shape != (x.size(-1),)
        or weight.device != x.device
        or weight.dtype != x.dtype
    ):
        return None
    record("rms_norm/compensated")
    rows = (
        x
        if x.is_contiguous() and not x.storage_offset()
        else x.clone(memory_format=torch.contiguous_format)
    )
    return x * torch.rsqrt(_energy(rows) / x.size(-1) + eps) * weight


class CompensatedRMS(TorchFunctionMode):
    """Opt in to compensated summation on eligible FP32 MPS inference rows."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.rms_norm or func is torch.nn.functional.rms_norm:
            result = _try_norm(*args, **(kwargs or {}))
            if result is not None:
                return result
        return func(*args, **(kwargs or {}))
