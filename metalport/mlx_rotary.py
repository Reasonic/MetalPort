"""Optional FP16 RMS normalization and interleaved rotary encoding for MLX."""
from functools import lru_cache
import platform

import mlx.core as mx


@lru_cache(maxsize=1)
def supported():
    """Legacy H3 policy. FastWan uses its own capability and timing checks."""
    return (mx.__version__ == "0.32.5" and platform.mac_ver()[0] == "26.6.2"
            and mx.device_info(mx.gpu).get("device_name") == "Apple M5")


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="rounded_rotate1", input_names=["x", "w", "co", "si"], output_names=["out"],
        source="""
        uint row=threadgroup_position_in_grid.x;
        uint j=thread_index_in_threadgroup*4;
        uint offset=row*W+j;
        threadgroup float energy[32];
        float4 a=float4(*reinterpret_cast<device const half4*>(x+offset));
        float s=0.f;
        for(uint i=0;i<4;i++) s+=a[i]*a[i];
        s=simd_sum(s);
        if(thread_index_in_simdgroup==0)energy[j/128]=s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane=thread_index_in_simdgroup;
        s=simd_sum(lane<W/128?energy[lane]:0.f);
        float factor=metal::precise::rsqrt(s/float(W)+1e-6f);
        half4 weight=*reinterpret_cast<device const half4*>(w+j);
        // MLX rounds the normalized values to half before applying weights.
        float4 u=float4(half4(a*factor)*weight);
        uint r=row*(D/2)+(j%D)/2;
        for(uint i=0;i<2;i++){
            float even=u[2*i],odd=u[2*i+1];
            // Preserve the two FP32 products before addition or subtraction.
            volatile float p=even*co[r+i],q=odd*si[r+i],u=odd*co[r+i],v=even*si[r+i];
            out[offset+2*i]=half(p-q);
            out[offset+2*i+1]=half(u+v);
        }
    """)


@lru_cache(maxsize=1)
def _capable():
    return (mx.metal.is_available() and callable(getattr(mx.fast, "metal_kernel", None))
            and all(_probe(n) for n in (1, 144, 8184, 8192)))


def fused_rms_rotary(x, w, cos, sin, heads, *, trial=False):
    if not available(trial=trial):
        return None
    return _run(x, w, cos, sin, heads)


def _run(x, w, cos, sin, heads):
    """Return BTHD, or None for a contract outside the measured dense path."""
    if (x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 1536 or heads != 12
            or not 0 < x.shape[1] <= 8192 or w.shape != (1536,)
            or x.dtype != mx.float16 or w.dtype != mx.float16
            or cos.shape != (1, x.shape[1], 1, 64) or sin.shape != cos.shape
            or cos.dtype != mx.float32 or sin.dtype != mx.float32
            or mx.default_device() != mx.gpu):
        return None
    rows = x.shape[1]
    # MLX materializes row-major inputs for this kernel, including sliced positions.
    return _kernel()(inputs=[x, w, cos, sin], template=[("D", 128), ("W", 1536)],
                     grid=(rows * 384, 1, 1), threadgroup=(384, 1, 1),
                     output_shapes=[(1, rows, 12, 128)], output_dtypes=[x.dtype])[0]


def _variants(rows):
    from .mlx_ops import rotary

    x = (
        mx.sin(mx.arange(rows * 1536, dtype=mx.float32))
        .reshape(1, rows, 1536)
        .astype(mx.float16)
    )
    w = mx.linspace(0.25, 1.75, 1536).astype(mx.float16)
    pos = mx.arange(rows * 64, dtype=mx.float32).reshape(1, rows, 1, 64)
    c, s = mx.cos(pos), mx.sin(pos)
    mx.eval(x, w, c, s)
    return {
        "separate": lambda: rotary(
            mx.fast.rms_norm(x, w, 1e-6).reshape(1, rows, 12, 128), c, s
        ),
        "fused": lambda: _run(x, w, c, s, 12),
    }


def _exact(a, b):
    return (
        b is not None
        and a.shape == b.shape
        and a.dtype == b.dtype
        and bool(mx.all(mx.isfinite(a)).item())
        and bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())
    )


def _probe(rows):
    runs = _variants(rows)
    return _exact(runs["separate"](), runs["fused"]())


@lru_cache(maxsize=1)
def _faster():
    from .autotune import select

    # MLX is lazy. Materialize every output inside the timing interval.
    def evaluate(fn):
        out = fn()
        mx.eval(out)
        return out

    runs = {name: lambda fn=fn: evaluate(fn) for name, fn in _variants(8192).items()}
    return (
        select("fastwan_rotary", (8192, 1536), runs, mx.synchronize, _exact) == "fused"
    )


def available(*, trial=False):
    """Explicit trials skip the speed requirement, never the numerical checks."""
    from .autotune import enabled

    try:
        if (
            mx.default_device() != mx.gpu
            or (trial is not True and not enabled())
            or not _capable()
        ):
            return False
        return trial is True or _faster()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False
