"""Metal operations for packed, multimodal MLX transformers.

Keep the two bfloat16 rounding points of eager multiply then add. In particular
an FMA in float followed by one conversion changes the denoising trajectory.
"""
from functools import lru_cache

import mlx.core as mx


@lru_cache(None)
def _kernel(kind):
    inputs, source = {
        "rotate": (["x", "c", "s"], """
            uint i = thread_position_in_grid.x;
            uint j = i % D;
            if (j >= R) {
                out[i] = x[i];
                return;
            }
            uint t = (i / (H * D)) % S;
            uint angle = t * R + j;
            bfloat other = j < R/2 ? -x[i + R/2] : x[i - R/2];
            volatile bfloat a = bfloat(x[i] * c[angle]);
            volatile bfloat b = bfloat(other * s[angle]);
            out[i] = bfloat(a + b);
        """),
        "affine": (["x", "scale", "shift", "ids"], """
            uint i = thread_position_in_grid.x;
            uint j = min(uint(ids[i / D]), uint(N - 1)) * D + i % D;
            volatile bfloat factor = bfloat(1.f + float(scale[j]));
            volatile bfloat product = bfloat(x[i] * factor);
            out[i] = bfloat(product + shift[j]);
        """),
        "residual": (["x", "delta", "gate", "ids"], """
            uint i = thread_position_in_grid.x;
            uint j = min(uint(ids[i / D]), uint(N - 1)) * D + i % D;
            volatile bfloat product = bfloat(delta[i] * gate[j]);
            out[i] = bfloat(x[i] + product);
        """),
    }[kind]
    return mx.fast.metal_kernel(name="metalport_packed_" + kind, input_names=inputs,
                                output_names=["out"], source=source)


def _launch(kind, x, *inputs, **constants):
    return _kernel(kind)(
        inputs=[x, *inputs], template=list(constants.items()),
        grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[x.shape], output_dtypes=[x.dtype],
    )[0]


def split_rotary(x, cos, sin):
    """Rotate a prefix of BTHD using split halves and per-token tables [T,R]."""
    if (x.ndim != 4 or cos.ndim != 2 or sin.shape != cos.shape or
            cos.shape[0] != x.shape[1] or not 0 < cos.shape[1] <= x.shape[3]
            or cos.shape[1] % 2 or not x.size):
        raise ValueError("Expected BTHD and matching [T, even rotary width] tables")
    r = cos.shape[1]
    c, s = cos.astype(x.dtype), sin.astype(x.dtype)
    if x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu and x.size < 2**32:
        return _launch("rotate", x, c, s, D=x.shape[3], H=x.shape[2], S=x.shape[1], R=r)
    a, b = mx.split(x[..., :r], 2, axis=-1)
    rotated = mx.concatenate([-b, a], axis=-1)
    return mx.concatenate([x[..., :r] * c[None, :, None] + rotated * s[None, :, None],
                           x[..., r:]], axis=-1)


def _packed(x, ids, table):
    return (x.ndim == 3 and x.shape[0] == 1 and 0 < x.size < 2**32
            and table.ndim == 2 and 0 < table.size < 2**32
            and table.shape[-1] == x.shape[-1] and ids.shape == (x.shape[1],)
            and ids.dtype in (mx.int32, mx.uint32) and x.dtype == table.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu)


def packed_affine(x, ids, scale, shift):
    """Apply x * (1 + scale) + shift using valid per-token row IDs."""
    if _packed(x, ids, scale) and scale.shape == shift.shape and shift.dtype == x.dtype:
        return _launch("affine", x, scale, shift, ids, D=x.shape[-1], N=scale.shape[0])
    return x * (1.0 + mx.take(scale, ids, axis=0)) + mx.take(shift, ids, axis=0)


def packed_residual(x, ids, gate, delta):
    """Apply x + gate * delta without materializing a [tokens, width] gate."""
    if _packed(x, ids, gate) and delta.shape == x.shape and delta.dtype == x.dtype:
        return _launch("residual", x, delta, gate, ids, D=x.shape[-1], N=gate.shape[0])
    return x + mx.take(gate, ids, axis=0) * delta


@lru_cache(None)
def _qkv_kernel():
    return mx.fast.metal_kernel(
        name="metalport_normalize_pack", input_names=["qkv", "qw", "kw", "cosine", "sine", "delta"],
        output_names=["queries", "keys", "values"],
        source="""
        // One SIMD group owns a head. RoPE pairs are 12 lanes apart.
        uint linear = thread_position_in_grid.x;
        uint row = linear / 32;
        uint lane = linear % 32;
        uint section = (row / H) % 3;
        uint token = row / (3 * H);
        uint target = ((row % H) * S + token) * 128 + lane * 4;
        if (token >= LENGTH) {
            device bfloat* dst = section == 0 ? queries : (section == 1 ? keys : values);
            *reinterpret_cast<device bfloat4*>(dst + target) = bfloat4(0);
            return;
        }
        uint start = linear * 4;
        bfloat4 data = *reinterpret_cast<const device bfloat4*>(qkv + start);
        if (ADAPTER) data += *reinterpret_cast<const device bfloat4*>(delta + start);
        if (section == 2) {
            *reinterpret_cast<device bfloat4*>(values + target) = data;
            return;
        }
        float acc = 0.f;
        for (uint j = 0; j < 4; ++j) {
            float x = float(data[j]);
            acc += x*x;
        }
        float inv = metal::precise::rsqrt(simd_sum(acc) / 128.f + 1.e-5f);
        uint partner = lane < 12 ? lane + 12 : (lane < 24 ? lane - 12 : lane);
        for (uint j = 0; j < 4; ++j) {
            uint channel = 4 * lane + j;
            bfloat weight = section ? kw[channel] : qw[channel];
            bfloat x = bfloat(float(data[j])*inv) * weight;
            float peer = simd_shuffle(float(x), ushort(partner));
            if (channel < 96) {
                uint index = token * 96 + channel;
                volatile bfloat a = x * cosine[index];
                volatile bfloat b = bfloat(channel < 48 ? -peer : peer) * sine[index];
                x = bfloat(a + b);
            }
            if (section) keys[target+j] = x;
            else queries[target+j] = x;
        }
    """)


def prepare_qkv(qkv, qw, kw, cos, sin, *, delta=None, pad64=False):
    """Add an optional adapter, normalize and rotate, optionally zero-filling a final tile."""
    if (qkv.ndim != 3 or qkv.shape[0] != 1 or qkv.shape[2] % 384 or not 0 < qkv.size < 2**32
            or qw.shape != (128,) or kw.shape != qw.shape
            or cos.shape != (qkv.shape[1], 96) or sin.shape != cos.shape
            or (delta is not None and (delta.shape != qkv.shape or delta.dtype != qkv.dtype))
            or any(t.dtype != mx.bfloat16 for t in (qkv, qw, kw, cos, sin))
            or mx.default_device() != mx.gpu):
        return None
    _, length, width = qkv.shape
    heads = width // 384
    rows = length + (-length % 64) if pad64 else length
    if rows * width >= 2**32:
        return None
    result = _qkv_kernel()(
        inputs=[qkv, qw, kw, cos, sin, qkv if delta is None else delta],
        template=[("H", heads), ("S", rows), ("LENGTH", length), ("ADAPTER", delta is not None)],
        grid=(rows * width // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, heads, rows, 128)] * 3, output_dtypes=[qkv.dtype] * 3)
    return tuple(t.swapaxes(1, 2) for t in result)



@lru_cache(None)
def _decoder_kernel():
    return mx.fast.metal_kernel(
        name="metalport_decoder_qk", input_names=["x", "co", "si"], output_names=["out"],
        source="""
        // MLX's FP32 mean of 64 squares accumulates in channel order.
        // A SIMD tree changes enough rounding points to alter decoded pixels.
        uint row = thread_position_in_grid.x;
        uint t = row / H;
        auto src = reinterpret_cast<const device half4*>(x + row*64);
        auto dst = reinterpret_cast<device half4*>(out + ((row % H)*S + t)*64);
        auto c = reinterpret_cast<const device half4*>(co + t*48);
        auto s = reinterpret_cast<const device half4*>(si + t*48);
        float total = 0.f;
        for (uint i = 0; i < 16; ++i) {
            float4 val = float4(src[i]);
            for (uint j = 0; j < 4; ++j) total += val[j]*val[j];
        }
        float inv = metal::precise::rsqrt(total/64.f + 1.e-5f);
        for (uint i = 0; i < 6; ++i) {
            half4 u = half4(float4(src[i])*inv);
            half4 v = half4(float4(src[i+6])*inv);
            volatile half4 a = u*c[i], b = v*s[i];
            volatile half4 p = v*c[i+6], q = u*s[i+6];
            dst[i] = a-b;
            dst[i+6] = p+q;
        }
        for (uint i = 12; i < 16; ++i) dst[i] = half4(float4(src[i])*inv);
    """)


def decoder_qk(x, cos, sin):
    """FP16 BTHD to BHTD with unweighted RMS and partial split-half RoPE."""
    if (x.ndim != 4 or x.shape[0] != 1 or x.shape[3] != 64 or not 0 < x.size < 2**32
            or cos.shape != (1, x.shape[1], 1, 48) or sin.shape != cos.shape
            or x.dtype != mx.float16 or mx.default_device() != mx.gpu):
        raise ValueError("Expected one sequence of FP16 64-channel heads and 48 rotary channels")
    _, length, heads, _ = x.shape
    return _decoder_kernel()(
        inputs=[x, cos.astype(x.dtype), sin.astype(x.dtype)], template=[("H", heads), ("S", length)],
        grid=(length * heads, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, heads, length, 64)], output_dtypes=[x.dtype])[0]


@lru_cache(maxsize=1)
def _probe_packed():
    """Check both reduction orders without consuming any generator state."""
    import mlx.nn as nn
    from .mlx_ops import adapter_swiglu, swiglu
    n = 37
    z = mx.arange(n * 384, dtype=mx.float32).reshape(1, n, 384)
    qkv = mx.sin(z).astype(mx.bfloat16)
    w = mx.linspace(0.1, 1.6, 128).astype(mx.bfloat16)
    angles = z[0, :, :96]
    c, s = (fn(angles).astype(mx.bfloat16) for fn in (mx.cos, mx.sin))
    delta = mx.cos(z).astype(qkv.dtype)
    actual = prepare_qkv(qkv, w, w, c, s, delta=delta)
    if actual is None:
        return False
    q, k, v = (t.reshape(1, n, 1, 128) for t in mx.split(qkv + delta, 3, axis=-1))
    for x, got in zip((q, k), actual[:2]):
        ref = split_rotary(mx.fast.rms_norm(x, w, 1e-5), c, s)
        if not mx.array_equal(ref, got).item():
            return False
    x = mx.cos(z).astype(mx.float16).reshape(1, n, 6, 64)
    g, u = mx.split(x, 2, axis=-1)
    if not mx.array_equal(swiglu(g, u), nn.silu(g) * u).item():
        return False
    gate, up = mx.split(qkv + delta, 2, axis=-1)
    fused = adapter_swiglu(*mx.split(qkv, 2, axis=-1), *mx.split(delta, 2, axis=-1))
    if not mx.array_equal(fused, nn.silu(gate) * up).item():
        return False
    f = x.astype(mx.float32)
    norm = f * mx.rsqrt(mx.mean(mx.square(f), axis=-1, keepdims=True) + 1e-5)
    c, s = (fn(angles[:, :48]).astype(mx.float16) for fn in (mx.cos, mx.sin))
    ref = split_rotary(norm.astype(x.dtype), c, s).swapaxes(1, 2)
    got = decoder_qk(x, c[None, :, None], s[None, :, None])
    return mx.array_equal(ref, got).item() and mx.array_equal(actual[2], v).item()


def packed_available():
    """Use only the measured stack and fall back if its Metal probe fails."""
    from .mlx_rotary import supported
    try:
        return mx.default_device() == mx.gpu and supported() and _probe_packed()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False
