"""Bounded-workspace SDPA over ordinary, windowed and block-sparse sequences."""

import os
from functools import lru_cache
from pathlib import Path

import torch
from .runtime import record
from .spatial import _base

_TYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}


@lru_cache(maxsize=24)
def _kernel(dtype, width, sparse, plain, masked):
    word = _TYPES[dtype]
    src = Path(__file__).with_suffix(".metal").read_text()
    return torch.mps.compile_shader(
        f"#define T {word}\n#define WIDTH {width}\n#define SPARSE {int(sparse)}\n"
        + f"#define MASKED {int(masked)}\n#define PLAIN {int(plain)}\n#define Input simdgroup_{word}8x8\n"
        + src
    ).tiled


def _pack(t, multiple):
    tail = (-t.size(2)) % multiple
    if tail:
        return torch.nn.functional.pad(t, (0, 0, 0, tail)).contiguous()
    return _base(t)


def tiled(q, k, v, *, scale=None, window=(-1, -1), csr=None, mask=None, _probe=False):
    """BHSD inference only. CSR inputs are validated host snapshots."""
    if (
        torch.is_grad_enabled()
        or torch.is_autocast_enabled("mps")
        or any(
            type(t) is not torch.Tensor
            or not t.is_mps
            or t.is_nested
            or t.layout != torch.strided
            or t.ndim != 4
            or t.device != q.device
            or t.dtype != q.dtype
            or t.is_neg()
            or t.is_conj()
            for t in (q, k, v)
        )
        or q.dtype not in _TYPES
        or k.shape != v.shape
    ):
        return None
    b, h, m, d = q.shape
    g, n = k.shape[1:3]
    if (
        min(b, h, m, g, n) < 1
        or h % g
        or k.size(0) != b
        or d != k.size(3)
        or d not in (32, 64, 80, 96, 128)
        or max(n, m) > 131072
        or max(b * h * ((m + 7) // 8 * 8), b * g * ((n + 15) // 16 * 16)) * d >= 2**31
    ):
        return None
    left, right = window
    if any(type(x) is not int or x < -1 or x >= 2**30 for x in (left, right)):
        return None
    scale = d**-0.5 if scale is None else scale
    if type(scale) not in (int, float) or not -3.4e38 <= scale <= 3.4e38:
        return None
    extra = ()
    if mask is not None:
        if (
            csr is not None
            or type(mask) is not torch.Tensor
            or mask.dtype != torch.bool
            or mask.device != q.device
            or mask.is_nested
            or mask.layout != torch.strided
            or mask.shape != (b, 1, m, n)
            or mask.numel() >= 2**31
        ):
            return None
        extra = (_base(mask), h)
    if csr is not None:
        ptr, cols, block = csr
        if (
            type(block) is not int
            or not 16 <= block <= 256
            or block % 16
            or not cols
            or len(cols) >= 2**31
            or len(ptr) != b * ((m + block - 1) // block) + 1
            or ptr[0] != 0
            or ptr[-1] != len(cols)
            or any(type(x) is not int or x < 0 or x >= len(cols) + 1 for x in ptr)
            or any(x > y for x, y in zip(ptr, ptr[1:]))
            or any(type(x) is not int or x < 0 or x * block >= n for x in cols)
        ):
            return None
        extra = (
            *(torch.tensor(a, dtype=torch.int32, device=q.device) for a in (ptr, cols)),
            h,
            block,
        )
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    plain = mask is None and csr is None and n % 16 == 0 and left == right == -1
    _kernel(q.dtype, d, csr is not None, plain, mask is not None)(
        _pack(q, 8),
        _pack(k, 16),
        _pack(v, 16),
        out,
        m,
        n,
        h // g,
        float(scale),
        left,
        right,
        *extra,
        threads=b * h * ((m + 7) // 8) * 32,
        group_size=32,
    )
    if not _probe:
        record("attention/tiled_sparse" if csr is not None else "attention/tiled")
    return out


@lru_cache(maxsize=24)
def _supported(dtype=torch.float32, width=64, kind="window"):
    """Exercise the actual SIMD lane mapping, including the last partial tile."""
    if dtype not in _TYPES or not torch.backends.mps.is_available():
        return False
    try:
        with torch.inference_mode():
            n = 32 if kind == "plain" else 29
            idx = torch.arange(n, device="cpu")
            # Nonuniform max positions and an exact one-hot softmax. Each
            # output component identifies its original value row and lane.
            order = (idx * 7 + 3) % n
            eye = torch.eye(n, width, device="cpu", dtype=torch.float32)
            v = (torch.arange(n * width, device="cpu").reshape(n, width) % 251).to(
                dtype
            )
            args = [
                (t.to(dtype)[None, None]).to("mps") for t in (eye[order] * 256, eye, v)
            ]
            options = {}
            if kind == "sparse":
                options["csr"] = ([0, 2, 4], [0, 1, 0, 1], 16)
            elif kind == "masked":
                options["mask"] = torch.ones(
                    (1, 1, n, n), dtype=torch.bool, device="mps"
                )
            elif kind == "window":
                options["window"] = (n, n)
            out = tiled(*args, scale=1.0, _probe=True, **options)
            if out is None or not torch.equal(out[0, 0].cpu(), v[order]):
                return False
            # Exercise normal softmax weights, masked lanes, tails and
            # sparse block selection against an independent CPU reference.
            gen = torch.Generator(device="cpu").manual_seed(41)
            data = torch.randn(3, 1, 1, n, width, generator=gen, device="cpu").to(dtype)
            mask = None
            if kind != "plain":
                delta = idx[:, None] - idx
                if kind == "masked":
                    mask = delta.remainder(3) != 1
                    options["mask"] = mask[None, None].to("mps")
                elif kind == "sparse":
                    mask = idx[:, None] // 16 == idx // 16
                    options["csr"] = ([0, 1, 2], [0, 1], 16)
                else:
                    options["window"] = (7, 2)
                    mask = (delta >= -2) & (delta <= 7)
            ref = torch.nn.functional.scaled_dot_product_attention(
                *data.double(), attn_mask=mask
            )
            out = tiled(*(x.to("mps") for x in data), _probe=True, **options)
            limit = {torch.float32: 1e-5, torch.float16: 0.001, torch.bfloat16: 0.004}
            return out is not None and bool(
                (ref - out.cpu().double()).norm() <= ref.norm() * limit[dtype]
            )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def preferred(q, k, v, *, scale=None, window=(-1, -1), csr=None, mask=None):
    """Use only measured regions. Preserve native rounding for unmasked dense inputs by default."""
    if (
        type(q) is not torch.Tensor
        or type(k) is not torch.Tensor
        or type(v) is not torch.Tensor
        or not q.is_mps
        or q.ndim != 4
        or k.ndim != 4
        or q.is_nested
        or k.is_nested
    ):
        return None
    b, h, m, d = q.shape
    n = k.size(2)
    if d not in (32, 64) or min(m, n) < 128:
        return None
    policy = os.environ.get("METALPORT_TILED_ATTENTION", "auto")
    if policy == "0":
        return None
    if mask is None and csr is None and window == (-1, -1):
        if b * h * m * n < 2**19:
            return None
        if policy != "1":
            return None
    kind = (
        "masked"
        if mask is not None
        else "sparse"
        if csr is not None
        else "plain"
        if window == (-1, -1) and n % 16 == 0
        else "window"
    )
    from .autotune import safe_to_probe

    if not safe_to_probe() or not _supported(q.dtype, d, kind):
        return None
    return tiled(q, k, v, scale=scale, window=window, csr=csr, mask=mask)


@lru_cache(maxsize=48)
def _append_supported(dtype, d, count, wide, interleaved):
    """Check writes and results on private scratch before touching a user's cache."""
    from .autotune import torch_exact
    from .cache_pages import rotate
    from .infer_paged import dense_decode
    from .runtime import session

    try:
        with session("mps"):
            old = 4096 if wide else 4095
            gen = torch.Generator(device="cpu").manual_seed(123)

            def draw(*shape, dt=dtype):
                return torch.randn(*shape, generator=gen, device="cpu").to("mps", dt)

            q = draw(1, 1, count, d)
            k, v = draw(1, 1, 1, d), draw(1, 1, 1, d)
            kc, vc = draw(1, old + 1, 1, d), draw(1, old + 1, 1, d)
            c, s = [draw(old + 1, d // 2, dt=torch.float32) for _ in range(2)]
            qr, kr = rotate(q, k, c, s, [old], interleaved, False)
            keys, values = kc.clone(), vc.clone()
            keys[:, old:] = kr
            values[:, old:] = v
            ref = dense_decode(
                qr.transpose(1, 2),
                keys.transpose(1, 2),
                values.transpose(1, 2),
                None,
                None,
            )
            out = append_rotary(
                q, k, v, kc, vc, c, s, old, interleaved, None, _probe=True
            )
            return (
                torch_exact(keys, kc)
                and torch_exact(values, vc)
                and torch_exact(ref.transpose(1, 2), out)
            )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def append_rotary(q, k, v, kc, vc, cos, sin, old, interleaved, scale, *, _probe=False):
    """One contiguous sequence with independent append inputs and full rotary."""
    from .infer_paged import _library, _head_tile, _split
    from .runtime import check_inference

    if (
        os.environ.get("METALPORT_TILED_ATTENTION") == "0"
        or q.shape[:2] != (1, 1)
        or k.shape[:2] != (1, 1)
        or kc.size(0) != 1
        or q.dtype not in (torch.float16, torch.float32)
        or torch.is_autocast_enabled("mps")
        or cos.dtype != torch.float32
        or cos.size(1) * 2 != q.size(3)
        or not 1023 <= old < 32768
        or any(
            type(x) is not torch.Tensor
            or x.layout != torch.strided
            or x.requires_grad
            or x.is_neg()
            or not x.is_contiguous()
            or x.storage_offset()
            or x.numel() >= 2**31
            for x in (q, k, v, kc, vc, cos, sin)
        )
    ):
        return None
    state = check_inference("fused rotary decode", q)
    if state and (state[1] or state[3] is not None):
        return None
    if any(x.data_ptr() in (kc.data_ptr(), vc.data_ptr()) for x in (cos, sin)):
        return None
    h, d = q.shape[2:]
    g = k.size(2)
    n = old + 1
    tile = _head_tile(h // g, d, d, n, q.dtype)
    parts = (n + 127) // 128
    scale = d**-0.5 if scale is None else scale
    if not tile or h * parts * (d + 3) > 4 * 1024**2 or abs(scale) > 3.4e38:
        return None
    count = tile[0]
    from .autotune import safe_to_probe

    if not _probe and (
        not safe_to_probe()
        or not _append_supported(q.dtype, d, count, parts > 32, interleaved)
    ):
        return None
    lib = _library(q.dtype, 0, True, True, parts > 32, (count, d, d), append=True)
    out = torch.empty_like(q)
    args = (
        0,
        0,
        h // count,
        g,
        d,
        n,
        float(scale),
        1,
        0,
        0,
        0,
        d,
        0,
        d,
        g * d,
        0,
        d,
        g * d,
        k,
        v,
        cos,
        sin,
        int(interleaved),
    )
    _split(lib, (q, kc, vc), args, (out, d, n), h, parts, d, count)
    record("attention/rotary_append")
    record("flash_attn_kvcache/contiguous")
    return out
