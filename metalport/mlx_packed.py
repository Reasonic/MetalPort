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
        name="metalport_normalize_pack", input_names=["qkv", "qw", "kw", "cosine", "sine"],
        output_names=["queries", "keys", "values"],
        source="""
        // One SIMD group owns a head. RoPE pairs are 12 lanes apart.
        uint linear = thread_position_in_grid.x;
        uint row = linear / 32;
        uint lane = linear % 32;
        uint section = (row / H) % 3;
        uint token = row / (3 * H);
        uint target = ((row % H) * S + token) * 128 + lane * 4;
        uint start = linear * 4;
        if (section == 2) {
            for (uint j = 0; j < 4; ++j) values[target+j] = qkv[start+j];
            return;
        }
        float acc = 0.f;
        for (uint j = 0; j < 4; ++j) {
            float x = float(qkv[start+j]);
            acc += x*x;
        }
        float inv = metal::precise::rsqrt(simd_sum(acc) / 128.f + 1.e-5f);
        uint partner = lane < 12 ? lane + 12 : (lane < 24 ? lane - 12 : lane);
        for (uint j = 0; j < 4; ++j) {
            uint channel = 4 * lane + j;
            bfloat weight = section ? kw[channel] : qw[channel];
            bfloat x = bfloat(float(qkv[start+j])*inv) * weight;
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


def prepare_qkv(qkv, qw, kw, cos, sin):
    """Return BTHD views of head-major Q/K/V for H3-style split RoPE, or None."""
    if (qkv.ndim != 3 or qkv.shape[0] != 1 or qkv.shape[2] % 384 or not 0 < qkv.size < 2**32
            or qw.shape != (128,) or kw.shape != qw.shape
            or cos.shape != (qkv.shape[1], 96) or sin.shape != cos.shape
            or any(t.dtype != mx.bfloat16 for t in (qkv, qw, kw, cos, sin))
            or mx.default_device() != mx.gpu):
        return None
    _, length, width = qkv.shape
    heads = width // 384
    result = _qkv_kernel()(
        inputs=[qkv, qw, kw, cos, sin], template=[("H", heads), ("S", length)],
        grid=(qkv.size // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, heads, length, 128)] * 3, output_dtypes=[qkv.dtype] * 3)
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
        uint src = row * 64;
        uint dst = ((row % H)*S + t)*64;
        float total = 0.f;
        for (uint i = 0; i < 64; ++i) {
            float val = float(x[src+i]);
            total += val*val;
        }
        float inv = metal::precise::rsqrt(total/64.f + 1.e-5f);
        for (uint i = 0; i < 24; ++i) {
            uint pos = t*48 + i;
            half u = half(float(x[src+i])*inv);
            half v = half(float(x[src+24+i])*inv);
            volatile half a = u*co[pos], b = v*si[pos];
            volatile half c = v*co[pos+24], d = u*si[pos+24];
            out[dst+i] = a-b;
            out[dst+24+i] = c+d;
        }
        for (uint i = 48; i < 64; ++i) out[dst+i] = half(float(x[src+i])*inv);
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
        grid=(length * heads, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, heads, length, 64)], output_dtypes=[x.dtype])[0]


@lru_cache(maxsize=1)
def _probe_packed():
    """Check both reduction orders without consuming any generator state."""
    n = 37
    z = mx.arange(n * 384, dtype=mx.float32).reshape(1, n, 384)
    qkv = mx.sin(z).astype(mx.bfloat16)
    w = mx.linspace(0.1, 1.6, 128).astype(mx.bfloat16)
    angles = z[0, :, :96]
    c, s = (fn(angles).astype(mx.bfloat16) for fn in (mx.cos, mx.sin))
    actual = prepare_qkv(qkv, w, w, c, s)
    if actual is None:
        return False
    q, k, v = (t.reshape(1, n, 1, 128) for t in mx.split(qkv, 3, axis=-1))
    for x, got in zip((q, k), actual[:2]):
        ref = split_rotary(mx.fast.rms_norm(x, w, 1e-5), c, s)
        if not mx.array_equal(ref, got).item():
            return False
    x = mx.cos(z).astype(mx.float16).reshape(1, n, 6, 64)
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
