"""Differential tests of Metal attention and first and second derivatives against eager CPU."""

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch

from metalport.benchmark import runtime_info
from metalport.compiler import compile_attention

EXTRA = (
    "swish",
    "saturate",
    "lv",
    "softsign",
    "inverse",
    "rectify",
    "logdecay",
    "exponential",
)


ACTIVATIONS = ("silu", "mish", "softplus", "logsigmoid", "log1psq", "lower", "upper", "equal")


GAUSSIAN = ("gelu", "erf", "erfc", "cdf_gate")


def score(mode):
    return {
        "dense": None,
        "gelu": lambda s, b, h, i, j: torch.nn.functional.gelu(s),
        "erf": lambda s, b, h, i, j: torch.erf(s),
        "erfc": lambda s, b, h, i, j: s.erfc(),
        "cdf_gate": lambda s, b, h, i, j: s * 0.5 * torch.erfc(-0.7071067811865476 * s),
        "silu": lambda s, b, h, i, j: torch.nn.functional.silu(s),
        "mish": lambda s, b, h, i, j: torch.nn.functional.mish(s),
        "softplus": lambda s, b, h, i, j: torch.nn.functional.softplus(s),
        "logsigmoid": lambda s, b, h, i, j: torch.nn.functional.logsigmoid(s),
        "log1psq": lambda s, b, h, i, j: s.square().log1p(),
        "lower": lambda s, b, h, i, j: torch.maximum(s, -0.3*s - 0.15),
        "upper": lambda s, b, h, i, j: s.minimum(0.2*s + 0.25),
        "equal": lambda s, b, h, i, j: torch.minimum(s, s),

        "swish": lambda s, b, h, i, j: s * s.sigmoid(),
        "saturate": lambda s, b, h, i, j: torch.clamp(s, min=-1.25, max=1.75),
        "lv": lambda s, b, h, i, j: (s.square() + 1.0).log(),
        "softsign": lambda s, b, h, i, j: s / torch.sqrt(1.0 + s * s),
        "inverse": lambda s, b, h, i, j: s * torch.rsqrt(1.0 + s * s),
        "rectify": lambda s, b, h, i, j: s.relu() - 0.05 * abs(i - j),
        "logdecay": lambda s, b, h, i, j: s - 0.03 * torch.log2(1.0 + abs(i - j)),
        "exponential": lambda s, b, h, i, j: torch.exp2(s.clamp(-2.0, 2.0)) * 0.25,
        "softcap": lambda s, b, h, i, j: 4.0 * torch.tanh(s / 4.0),
        "alibi": lambda s, b, h, i, j: s + (j - i) * (h + 1) * 0.002,
        "gated": lambda s, b, h, i, j: torch.where(i >= j, torch.sin(s), torch.cos(s)),
        "quadratic": lambda s, b, h, i, j: s * (1.0 - 0.01 * s),
        "distance": lambda s, b, h, i, j: s - 0.01 * abs(i - j),
    }[mode]


def config(seed, large=False, decode=False):
    rng = random.Random(seed)
    pick = rng.choice
    b, h = pick([1, 1, 2]), pick([1, 2, 3, 4, 6, 8])
    g = pick([j for j in range(1, h + 1) if h % j == 0])
    m = pick([1, 2, 7, 16, 31, 64, 127, 131] if not large else [7, 17, 64, 129, 257])
    n = pick(
        [1, 2, 31, 64, 127, 128, 129, 251, 257]
        if not large
        else [511, 1023, 1024, 1025, 2047, 4099]
    )
    if decode:
        b = 1
        m = pick([1, 2, 4, 8, 16])
        n = pick([4096, 8193, 16384, 32767])
        g = pick([1, 1, min(h, 2)]) if h % 2 == 0 else 1
    while b * h * m * n > 3000000:
        m = max(m // 2, 1)
    d = pick(
        [1, 8, 13, 32, 64, 80, 127, 128, 192, 256, 320]
        if not large
        else [64, 80, 128, 256]
    )
    return dict(
        b=b,
        h=h,
        g=g,
        m=m,
        n=n,
        d=d,
        dv=pick([1, 7, 32, 64, 96, 129, 256, d]),
        dtype=pick(["float32", "float16", "bfloat16"]),
        mode=pick(["dense", "softcap", "alibi", "gated", "quadratic", "distance"]),
        bias=pick(["none", "bool", "matrix", "padding", "head"]),
        causal=pick([False, True]),
        strided=pick([False, True]),
        aux=pick([False, True]),
    )


def check(cfg, seed, precise_scores=False, *, peak_control=None):
    b, h, g, m, n, d, v = [cfg[k] for k in ("b", "h", "g", "m", "n", "d", "dv")]
    typ = getattr(torch, cfg["dtype"])
    gen = torch.Generator().manual_seed(seed)

    def noise(*sizes):
        return torch.randn(*sizes, generator=gen)

    inputs = [
        noise(*shape).to(typ) for shape in ((b, h, m, d), (b, g, n, d), (b, g, n, v))
    ]

    def on_device(t):
        if cfg["strided"]:
            z = torch.empty(
                (*t.shape[:-1], t.size(-1) * 2 + 1), device="mps", dtype=t.dtype
            )[..., 1::2]
            z.copy_(t)
        else:
            z = t.to("mps")
        return z.requires_grad_()

    metal = [on_device(x) for x in inputs]
    host = [x.float().requires_grad_() for x in inputs]
    q, k, val = host

    def repeat(a):
        return a.repeat_interleave(h // g, 1)

    if precise_scores:
        # Independent oracle for sharp cutoffs. The device receives a
        # float32 scale and the score program consumes a float32 value.
        # Round the dot product only after the affine transform.
        scale = torch.tensor(d**-0.5, dtype=torch.float32).item()
        s = (q.double() @ repeat(k).double().transpose(-2, -1)) * scale
    else:
        s = (q @ repeat(k).transpose(-2, -1)) * (d**-0.5)
    ih = torch.arange(h).view(1, -1, 1, 1)
    i = torch.arange(m).view(-1, 1)
    j = torch.arange(n)
    bias = cfg["bias"]
    ok = torch.ones((m, n), dtype=torch.bool)
    mask = None
    if bias == "bool":
        ok = noise(m, n) > 0.2
        mask = ok.to("mps")
    elif bias != "none":
        add = noise(
            *{"matrix": (m, n), "padding": (b, 1, 1, n), "head": (1, h, 1, n)}[bias]
        ).requires_grad_()
        mask = add.detach().to("mps").requires_grad_()
        host.append(add)
        s = s + add
    s = s.float()
    transform = score(cfg["mode"])
    if transform:
        if cfg.get("precise_gaussian") and cfg["mode"] in GAUSSIAN:
            # Diagnostic only. Keep the FP32 argument and round the resulting
            # function once. The ordinary CPU reference remains the default.
            s = transform(s.double(), 0, ih, i, j).float()
        elif cfg.get("precise_trig") and cfg["mode"] == "gated":
            # Separate from the CPU FP32 test. Round sin/cos once from a
            # double evaluation at the same FP32 argument.
            s = transform(s.double(), 0, ih, i, j).float()
        else:
            s = transform(s, 0, ih, i, j)
    visible = None
    if cfg["causal"]:

        def visible(b, h, i, j):
            return j <= i + (n - m)

        ok = ok & (j <= i + n - m)
    s = s.masked_fill(~ok, -torch.inf)
    valid = ok.any(-1)
    safe = s.masked_fill(~valid[:, None], 0.0)
    out = (safe.softmax(-1) * valid[:, None]) @ repeat(val)
    lse = safe.logsumexp(-1)
    dy = noise(*out.shape).to(typ)
    ds = noise(*lse.shape) * valid if cfg["aux"] else torch.zeros_like(lse)
    options = {"score_backend": "compensated" if cfg.get("compensated") else "native"} if cfg.get("native_scores") else {}
    op = compile_attention(transform, visible, erf_mode=cfg.get("erf_mode", "precise"))
    actual, stats = op(*metal, mask=mask, aux=True, **options)
    host_outputs, host_grads = [out, lse], [dy.float(), ds]
    if cfg.get("peak"):
        peak = safe.amax(-1) if peak_control is None else peak_control(s, safe, stats)
        host_outputs.append(peak)
        host_grads.append(noise(*lse.shape) * valid)
    second = cfg.get("second", False)
    cpu = torch.autograd.grad(host_outputs, host, host_grads, create_graph=second)
    params = metal + ([mask] if mask is not None and mask.requires_grad else [])
    outputs = [actual, stats[..., 0]]
    if cfg.get("peak"):
        outputs.append(stats[..., 1])
    grads = torch.autograd.grad(
        outputs, params, [dy.to("mps"), *(x.to("mps") for x in host_grads[1:])],
        create_graph=second,
    )
    labels = ["out", "dq", "dk", "dv", "db"][:1+len(cpu)]
    if second:
        directions = [noise(*x.shape).to(y.dtype) for x, y in zip(host, params)]
        cpu_hvp = torch.autograd.grad(cpu, host, [x.float() for x in directions])
        metal_hvp = torch.autograd.grad(grads, params, [x.to("mps") for x in directions])
        cpu += cpu_hvp
        grads += metal_hvp
        labels += ["hvp_" + k for k in labels[1:]]
    assert actual.is_mps and stats.is_mps and all(t.is_mps for t in grads)
    refstats = torch.stack((lse.masked_fill(~valid, -torch.inf), s.amax(-1)), -1)
    torch.testing.assert_close(stats.detach().cpu(), refstats, atol=4e-5, rtol=4e-5)
    errors = {}
    for label, z, a in zip(
        labels, (actual, *grads), (out, *cpu), strict=True
    ):
        t = a.detach().to(z.dtype).float()
        diff = z.detach().float().cpu() - t
        error = float(diff.norm() / max(float(t.norm()), 1e-3))
        tol = {torch.float32: 5e-5, torch.float16: 0.002, torch.bfloat16: 0.012}[
            z.dtype
        ]
        assert torch.isfinite(diff).all() and (error < tol or diff.abs().max() < tol), (
            label,
            error,
            float(diff.abs().max()),
        )
        errors[label] = error
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=701000)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--large", action="store_true")
    p.add_argument("--decode", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--extended", action="store_true")
    modes.add_argument("--gaussian", action="store_true")
    modes.add_argument("--activations", action="store_true")
    p.add_argument("--peak", action="store_true", help="Include the maximum-score derivative")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--second", action="store_true", help="Check Hessian-vector products")
    p.add_argument("--precise-gaussian", action="store_true",
                   help="Separate diagnostic using double CPU Gaussian scores")
    p.add_argument("--precise-trig", action="store_true")
    p.add_argument("--erf-only", action="store_true",
                   help="Use erf on every sampled Gaussian shape")
    p.add_argument("--erf-mode", choices=("precise", "torch_arm"), default="precise",
                   help="Choose Metal erf arithmetic independently of the CPU reference")
    p.add_argument("--precise-scores", action="store_true")
    p.add_argument("--fp32", action="store_true", help="Use FP32 for every sampled shape")
    p.add_argument("--native-scores", action="store_true", help="Test compiled score maps and native FP32 reductions")
    p.add_argument("--compensated", action="store_true", help="Use FP32 score maps with compensated QK dots")
    p.add_argument("--inverse", action="store_true",
                   help="Use inverse-root scores across alternating large, decode and regular shapes")
    p.add_argument("--seconds", type=float)
    a = p.parse_args()
    if a.precise_gaussian and not a.gaussian:
        p.error("--precise-gaussian requires --gaussian")
    if (a.erf_only or a.erf_mode != "precise") and not a.gaussian:
        p.error("erf options require --gaussian")
    if a.gaussian and (a.extended or a.activations):
        p.error("--gaussian cannot be combined with other score families")
    if a.compensated:
        a.native_scores = True
    if a.inverse and any((a.wide, a.extended, a.gaussian, a.activations, a.large, a.decode)):
        p.error("--inverse already varies shape and fixes the score function")
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    software = runtime_info(torch)
    start = time.monotonic()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    failures = Counter()
    with a.out.open("x") as f:
        for ix in range(a.count):
            seed = a.seed + ix
            cfg = config(seed, a.large, a.decode)
            if a.inverse:
                cfg = config(seed, large=ix % 3 == 0, decode=ix % 3 == 1)
                cfg["mode"] = "inverse"
            if a.second:
                cfg["second"] = True
            if a.precise_gaussian:
                cfg["precise_gaussian"] = True
            if a.precise_trig:
                cfg["precise_trig"] = True
            if a.peak:
                cfg["peak"] = True
            if a.extended:
                cfg["mode"] = EXTRA[seed % len(EXTRA)]
            if a.gaussian:
                cfg["mode"] = "erf" if a.erf_only else GAUSSIAN[seed % len(GAUSSIAN)]
                cfg["erf_mode"] = a.erf_mode
            if a.activations:
                cfg["mode"] = ACTIVATIONS[seed % len(ACTIVATIONS)]
            if a.wide:
                cfg["d"] = (257, 320, 384, 511, 512, 768, 1023, 1024)[(seed // 8) % 8]
                cfg["dv"] = (257, 512, 769, 1024)[seed % 4]
                cfg["h"] = min(cfg["h"], 4)
                if cfg["h"] % cfg["g"]:
                    cfg["g"] = 1
                cfg["b"] = 1
                cfg["n"] = min(1024, cfg["n"])
                cfg["m"] = min(64, cfg["m"])
            if a.fp32 or a.native_scores:
                cfg["dtype"] = "float32"
            if a.native_scores:
                cfg["native_scores"] = True
            if a.compensated:
                cfg["compensated"] = True
            row = dict(seed=seed, config=cfg)
            try:
                row["errors"] = check(cfg, seed, a.precise_scores)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:400]}"
                failures[msg.splitlines()[0][:85]] += 1
                row["failure"] = msg
            f.write(json.dumps(row, allow_nan=False) + "\n")
            if (ix + 1) % 25 == 0:
                f.flush()
            if (ix + 1) % 200 == 0:
                print(
                    ix + 1,
                    round(time.monotonic() - start, 1),
                    sum(failures.values()),
                    flush=True,
                )
            if a.seconds and time.monotonic() - start >= a.seconds:
                break
    print(ix + 1, round(time.monotonic() - start, 2), failures.most_common(4))
    a.out.with_suffix(".meta.json").write_text(
        json.dumps(
            dict(
                software=software,
                implicit_fallback=False,
                seed=a.seed,
                samples=ix + 1,
                large=a.large,
                decode=a.decode,
                extended=a.extended,
                activations=a.activations,
                gaussian=a.gaussian,
                precise_gaussian=a.precise_gaussian,
                erf_mode=a.erf_mode,
                erf_only=a.erf_only,
                wide=a.wide,
                second=a.second,
                precise_scores=a.precise_scores,
                peak=a.peak,
                precise_trig=a.precise_trig,
                inverse=a.inverse,
                native_scores=a.native_scores,
                compensated=a.compensated,
                fp32=a.fp32 or a.native_scores,
                elapsed_s=time.monotonic() - start,
                failed=sum(failures.values()),
            ),
            indent=2,
        )
        + "\n"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
