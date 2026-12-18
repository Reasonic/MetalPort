"""Optional MLX affine 4-bit projections for long prefill and diffusion.

Use the installed MLX NAX implementation for the arithmetic. March through
64-row tiles of the same output columns first so adjacent workgroups can
reuse a panel of packed weights. No weight conversion or split-K reduction.
"""
from functools import lru_cache
from pathlib import Path

import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    # MLX's private template API is version-specific. Keep the original
    # headers in the user's MLX installation and assemble them at runtime.
    root = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels"
    files = ("steel/defines.h", "steel/utils.h", "steel/utils/type_traits.h",
             "steel/utils/integral_constant.h", "steel/gemm/nax.h", "quantized_nax.h")
    header = "\n".join(line for name in files for line in (root / name).read_text().splitlines()
                       if not line.startswith(('#include "', '#pragma once')))
    return mx.fast.metal_kernel(
        name="metalport_q4_rows", input_names=["x", "w", "scales", "biases"],
        output_names=["out"], header=header, source="""
        // Double-buffer 64x64 dequantized tiles with MLX's eight-element padding.
        threadgroup bfloat scratch[2 * 64 * (64 + 8)];
        uint lane = thread_index_in_threadgroup;
        uint3 tile = threadgroup_position_in_grid.yxz;
        qmm_t_nax_staged_impl<bfloat, 64, 4, bfloat, 64, 64, 64, 16>(
            w, scales, biases, x, out, scratch,
            x_shape[1], w_shape[0], x_shape[0], x_shape[1],
            tile, lane / 32, lane % 32);
    """)


def _rows(x, w, scales, biases):
    flat = x.reshape(-1, x.shape[-1])
    m, n = flat.shape[0], w.shape[0]
    out = _kernel()(inputs=[flat, w, scales, biases],
                    grid=(((m + 63) // 64) * 128, n // 64, 1),
                    threadgroup=(128, 1, 1), output_shapes=[(m, n)],
                    output_dtypes=[mx.bfloat16])[0]
    return out.reshape(*x.shape[:-1], n)


@lru_cache(maxsize=1)
def _probe():
    # Include a partial last tile and both signs. Leave the RNG untouched.
    x = mx.sin(mx.arange(257 * 512).reshape(257, 512).astype(mx.float32)).astype(mx.bfloat16)
    w, s, b = mx.quantize(x[:192], group_size=64, bits=4)
    ref = mx.quantized_matmul(x, w, s, b, group_size=64, bits=4)
    got = _rows(x, w, s, b)
    return mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def available():
    """Fail closed on a different runtime, missing headers or numeric mismatch."""
    from .mlx_rotary import supported
    try:
        return (mx.default_device() == mx.gpu and supported() and mx.metal.is_nax_available()
                and _probe())
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def try_q4_matmul(x, w, scales, biases):
    """Return x @ W.T for affine, group-64 uint4 weights, or None for MLX fallback.

    The packed weight is a single shared [N, K/8] uint32 matrix. Batch and
    sequence dimensions of x are independent rows. Keep short prompts, small
    matrices and incompatible layouts on the stock MLX dispatch.
    """
    if (x.ndim < 2 or w.ndim != 2 or x.dtype != mx.bfloat16 or w.dtype != mx.uint32
            or scales.dtype != x.dtype or biases.dtype != x.dtype):
        return None
    k, n = x.shape[-1], w.shape[0]
    if (not 4096 <= k <= 32768 or k % 64 or not 1024 <= n <= 32768 or n % 64
            or w.shape[1] != k // 8 or scales.shape != (n, k // 64)
            or biases.shape != scales.shape or not 2048 <= x.size // k <= 32767
            or not available()):
        return None
    return _rows(x, w, scales, biases)
