"""Optional frozen BF16 adapter and modulation fusions for MLX inference.

The output update uses precomputed low-rank activations and a shared
output-by-rank weight. All helpers return None on unsupported layouts.
"""
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

from .mlx_packed import _packed


@lru_cache(maxsize=3)
def _kernel(kind):
    header = ""
    outputs = ["out"]
    if kind in ("adapter", "adapter_qkv"):
        root = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels/steel"
        files = ("defines.h", "utils.h", "utils/type_traits.h", "utils/integral_constant.h",
                 "gemm/nax.h", "gemm/params.h", "gemm/transforms.h", "gemm/gemm_nax.h")
        header = "\n".join(line for name in files for line in (root / name).read_text().splitlines()
                           if not line.startswith(('#include "', '#pragma once'))) + "\n"
        inputs = ["low", "weight", "base", "skip", "gate", "ids"]
        if kind == "adapter_qkv":
            inputs = ["base", "low", "weight", "qqw", "qkw", "cosine", "sine"]
            outputs = ["queries", "keys", "values"]
    else:
        inputs = ["x", "ids", "weight", "scale", "shift"]
    return mx.fast.metal_kernel(
        name="metalport_" + kind, input_names=inputs, output_names=outputs, header=header,
        source=Path(__file__).with_name("mlx_" + kind + ".metal").read_text(),
        compile_options={"math_mode": "safe"})


def _adapter(base, low, weight, residual):
    swiglu = residual is None
    width = base.shape[-1] // (2 if swiglu else 1)
    flat = low.reshape(-1, low.shape[-1])
    rows, cols = (flat.shape[0] + 15) // 16, width // 128
    # Unused inputs are eliminated at compile time. Alias existing buffers.
    skip, ids, gate = (base, weight, weight) if swiglu else residual
    return _kernel("adapter")(
        inputs=[flat, weight, base, skip, gate, ids], template=[("SWIGLU", swiglu)],
        grid=(cols*128, rows, 1) if swiglu else (rows*128, cols, 1),
        threadgroup=(128, 1, 1), output_shapes=[(*base.shape[:-1], width)],
        output_dtypes=[base.dtype])[0]


def _adapter_qkv(base, low, weight, qw, kw, cos, sin, pad64):
    _, n, width = base.shape
    pitch = n + (-n % 64) if pad64 else n
    heads = width // 384
    result = _kernel("adapter_qkv")(
        inputs=[base, low, weight, qw, kw, cos, sin], template=[("PITCH", pitch)],
        grid=(heads * 3 * 64, (pitch + 15) // 16, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, heads, pitch, 128)] * 3, output_dtypes=[base.dtype] * 3)
    return tuple(t.swapaxes(1, 2) for t in result)


def _modulation(x, weight, ids, scale, shift):
    return _kernel("modulation")(
        inputs=[x, ids, weight, scale, shift], template=[("W", x.shape[-1])],
        grid=(1024*x.shape[1], 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


@lru_cache(maxsize=10)
def _probe(kind, width):
    from .mlx_ops import adapter_swiglu
    from .mlx_packed import packed_affine, packed_residual, prepare_qkv

    def data(n, d, factor):
        a = mx.arange(n*d, dtype=mx.float32).reshape(n, d)
        return mx.sin(a * factor).astype(mx.bfloat16)

    n = 123
    ids = mx.arange(n) % 3
    if kind == "adapter_qkv":
        low = data(n, width, .041)[None]
        w = data(768, width, .019)
        base = data(n, 768, .011)[None]
        args = (data(1, 128, .017)[0], data(1, 128, .023)[0],
                data(n, 96, .047), data(n, 96, .037))
        want = prepare_qkv(base, *args, delta=low @ w.T, pad64=True)
        got = _adapter_qkv(base, low, w, *args, True)
        return all(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
                   for a, b in zip(got, want))
    if kind == "modulation":
        x = data(n, width, .013)[None]
        w = data(1, width, .021)[0]
        scale, shift = mx.split(data(3, 2*width, .017), 2, axis=1)
        want = packed_affine(mx.fast.rms_norm(x, w, 1.e-5), ids, scale, shift)
        got = _modulation(x, w, ids, scale, shift)
    else:
        low = data(n, width, .041)[None]
        w = data(1024, width, .019)
        base = data(n, 1024, .011)[None]
        update = low @ w.T
        if kind == "swiglu":
            want = adapter_swiglu(*mx.split(base, 2, axis=-1), *mx.split(update, 2, axis=-1))
            got = _adapter(base, low, w, None)
        else:
            residual = (data(n, 1024, .007)[None], ids, data(3, 1024, .031))
            want = packed_residual(*residual, base + update)
            got = _adapter(base, low, w, residual)
    return mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()


def _available(kind, width):
    from .mlx_rotary import supported
    try:
        return (mx.default_device() == mx.gpu and supported() and mx.metal.is_nax_available()
                and _probe(kind, width))
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def try_adapter(base, low, weight, residual=None):
    """Fuse base + low @ weight.T with gate-first SwiGLU or an indexed residual."""
    if (base.ndim < 2 or low.ndim != base.ndim or low.shape[:-1] != base.shape[:-1]
            or low.shape[-1] not in (64, 128) or weight.shape != (base.shape[-1], low.shape[-1])
            or not 1024 <= base.shape[-1] <= 32768 or not 1024 <= low.size // low.shape[-1] <= 32767
            or any(t.dtype != mx.bfloat16 for t in (base, low, weight))):
        return None
    if residual is None:
        if base.shape[-1] % 256:
            return None
        kind = "swiglu"
    else:
        x, ids, gate = residual
        if (base.shape[-1] % 128 or x.shape != base.shape or x.dtype != base.dtype
                or not _packed(x, ids, gate) or gate.size >= 2**31):
            return None
        kind = "residual"
    if not _available(kind, low.shape[-1]):
        return None
    return _adapter(base, low, weight, residual)


def try_modulation(x, weight, ids, scale, shift):
    """Fuse weighted RMSNorm (epsilon 1e-5) with an indexed affine transform."""
    if (not _packed(x, ids, scale) or scale.shape != shift.shape or shift.dtype != x.dtype
            or weight.shape != (x.shape[-1],) or weight.dtype != x.dtype
            or not 1024 <= x.shape[1] <= 32767 or not 4096 <= x.shape[-1] <= 12288
            or x.shape[-1] % 128 or not _available("modulation", x.shape[-1])):
        return None
    return _modulation(x, weight, ids, scale, shift)


def try_adapter_qkv(base, low, weight, qw, kw, cos, sin, *, pad64=False):
    """Project the adapter directly into packed Q/K/V with 96 rotary channels."""
    if (base.ndim != 3 or base.shape[0] != 1 or not 1024 <= base.shape[1] <= 32767
            or not 0 < base.shape[2] <= 32768 or base.shape[2] % 384
            or low.ndim != 3 or low.shape[:2] != base.shape[:2] or low.shape[-1] not in (64, 128)
            or weight.shape != (base.shape[2], low.shape[-1])
            or qw.shape != (128,) or kw.shape != qw.shape
            or cos.shape != (base.shape[1], 96) or sin.shape != cos.shape
            or any(t.dtype != mx.bfloat16 for t in (base, low, weight, qw, kw, cos, sin))
            or not _available("adapter_qkv", low.shape[-1])):
        return None
    return _adapter_qkv(base, low, weight, qw, kw, cos, sin, pad64)
