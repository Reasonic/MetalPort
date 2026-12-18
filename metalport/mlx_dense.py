"""Dense, unmasked self-attention for head-major, 64-row padded MLX tensors."""
from functools import lru_cache
from pathlib import Path

import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    root = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels/steel"
    files = ("defines.h", "utils/type_traits.h", "utils/integral_constant.h", "attn/nax.h")
    header = "\n".join(line for name in files for line in (root / name).read_text().splitlines()
                       if not line.startswith(('#include "', '#pragma once')))
    header += """
struct MPMax { static METAL_FUNC float apply(float a, float b) { return max(a, b); } };
struct MPAdd { static METAL_FUNC float apply(float a, float b) { return a + b; } };
struct MPMul { static METAL_FUNC float apply(float a, float b) { return a * b; } };
struct MPExp { static METAL_FUNC float apply(float a, float b) { return fast::exp2(a - b); } };
"""
    return mx.fast.metal_kernel(
        name="metalport_dense128", input_names=["q", "k", "v", "valid_rows"],
        output_names=["out"], header=header,
        source=Path(__file__).with_suffix(".metal").read_text(),
        compile_options={"math_mode": "safe"})


def padded_attention(q, k, v, length):
    """BTHD views of zero-padded BHSD inputs to unpadded BTHD. Inference only."""
    if (q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[0] != 1
            or not isinstance(length, int) or not 16 <= length <= 32767
            or q.shape[1] != (length + 63) // 64 * 64 or q.shape[3] != 128
            or not 0 < q.size < 2**31 or q.dtype not in (mx.bfloat16, mx.float16)
            or q.dtype != k.dtype or q.dtype != v.dtype):
        raise ValueError("Expected matching 128-channel heads padded to the next 64 rows")
    _, rows, heads, _ = q.shape
    result = _kernel()(
        inputs=[a.swapaxes(1, 2) for a in (q, k, v)] + [mx.array([length], mx.int32)],
        template=[("T", q.dtype), ("TILE", 64), ("BLOCK", 32), ("D", 128)],
        grid=(heads * rows * 2, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[q.shape], output_dtypes=[q.dtype])[0]
    return result[:, :length]


@lru_cache(maxsize=2)
def _probe(dtype):
    from .mlx_ops import full_attention_by_head
    # Test both a partially used 32-key tile and an entirely padded final tile.
    for n in (257, 319):
        z = mx.arange(2 * n * 128, dtype=mx.float32).reshape(1, 2, n, 128)
        inputs = [mx.sin(z * f).astype(dtype) for f in (.123, .317, .743)]
        ref = full_attention_by_head(*(a.swapaxes(1, 2) for a in inputs))
        padded = [mx.pad(a, [(0, 0), (0, 0), (0, -n % 64), (0, 0)]).swapaxes(1, 2)
                  for a in inputs]
        out = padded_attention(*padded, n)
        if not mx.array_equal(out.view(mx.uint16), ref.view(mx.uint16)).item():
            return False
    return True


def available(dtype):
    from .mlx_rotary import supported
    try:
        return (mx.default_device() == mx.gpu and dtype in (mx.float16, mx.bfloat16)
                and supported() and mx.metal.is_nax_available() and _probe(dtype))
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False
