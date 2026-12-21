"""Local, model-free Apple GPU validation. No chip-name eligibility rules."""

from importlib.util import find_spec

import torch
from . import autotune, linear_cache, tiled
from .compiler import decode


def _packed():
    if not linear_cache._supported():
        return False
    # Versioned weights, with a different activation after packing.
    with torch.inference_mode(False), torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(108)
        w = torch.randn(1024, 1024, generator=gen, device="cpu").mul_(0.02)
        weight = torch.nn.Parameter(w.bfloat16().float().to("mps"))
        cache = linear_cache.LinearCache()
        for i in range(3):
            x = torch.randn(1, 1024, generator=gen, device="cpu").to("mps")
            y = cache.linear(x, weight)
            if i and not autotune.torch_exact(torch.nn.functional.linear(x, weight), y):
                return False
        return True


def _decoder():
    gen = torch.Generator(device="cpu").manual_seed(317)

    def draw(*shape):
        return torch.randn(*shape, device="cpu", generator=gen).to("mps")

    x, w = draw(1, 1, 1024), draw(1024)
    q, k = draw(1, 14, 1, 64), draw(1, 2, 1, 64)
    c, s = draw(1, 1, 64), draw(1, 1, 64)
    decode._tuned_norm(x, w, 1e-6)
    decode._tuned_rotate(q, k, c, s)
    # Check new values against unfused PyTorch, even if it won the race.
    x, q, k = draw(*x.shape), draw(*q.shape), draw(*k.shape)
    expected = w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))
    return autotune.torch_exact(expected, decode._normalize(x, w, 1e-6)) and all(
        autotune.torch_exact(a, b)
        for a, b in zip(
            decode._rotary(q, k, c, s), decode._rotate(q, k, c, s), strict=True
        )
    )


def _mlx():
    from . import mlx_rotary

    if not mlx_rotary.available(trial=True):
        return False
    mlx_rotary.available()
    return True


def validate():
    checks = {}

    def check(name, fn):
        try:
            checks[name] = "pass" if fn() else "rejected"
        except (
            AttributeError,
            ImportError,
            RuntimeError,
            OSError,
            TypeError,
            ValueError,
        ) as e:
            checks[name] = f"unavailable ({type(e).__name__})"

    check("packed projection", _packed)
    check("FP32 normalization and rotary", _decoder)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for width in (32, 64):
            for kind in ("plain", "window", "masked", "sparse"):
                check(
                    f"tiled {dtype} {width} {kind}",
                    lambda: tiled._supported(dtype, width, kind),
                )
    for dtype in (torch.float16, torch.float32):
        check(
            f"rotary cache append {dtype}",
            lambda: tiled._append_supported(dtype, 64, 4, False, True),
        )
    if find_spec("mlx") is None:
        checks["FastWan rotary"] = "skipped (MLX not installed)"
    else:
        check("FastWan rotary", _mlx)
    return checks
