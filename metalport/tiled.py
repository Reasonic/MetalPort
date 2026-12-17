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


def tiled(q, k, v, *, scale=None, window=(-1, -1), csr=None, mask=None):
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
    record("attention/tiled_sparse" if csr is not None else "attention/tiled")
    return out


@lru_cache(maxsize=1)
def _supported():
    # The SIMD matrix lane mapping is specific to the validated device.
    return (
        hasattr(torch.backends.mps, "get_name")
        and torch.backends.mps.get_name() == "Apple M5"
        and hasattr(torch.mps, "compile_shader")
    )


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
        or not _supported()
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
    return tiled(q, k, v, scale=scale, window=window, csr=csr, mask=mask)


def append_rotary(q, k, v, kc, vc, cos, sin, old, interleaved, scale):
    """One contiguous sequence with independent append inputs and full rotary."""
    from .infer_paged import _library, _head_tile, _split
    from .runtime import check_inference

    if (
        not _supported()
        or os.environ.get("METALPORT_TILED_ATTENTION") == "0"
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
