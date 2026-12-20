"""Test scalar composition in fused attention against independent FP64 autograd."""

import torch
from torch.nn import functional as F

from metalport.compiler.attention import compile_attention
from metalport.runtime import session

FORMS = ("grouped", "learned", "causal", "logsumexp", "additive")
MODIFIERS = {
    "alpha_add": lambda x, y: torch.add(x, y, alpha=0.23),
    "alpha_sub": lambda x, y: x.sub(y, alpha=0.17),
    "lerp": lambda x, y: torch.lerp(x, y, torch.sigmoid(x)),
    "addcmul": lambda x, y: torch.addcmul(y, x, y, value=-0.75),
    "addcdiv": lambda x, y: torch.addcdiv(x, y, 1.25 + x.square(), value=0.5),
    "power": lambda x, y: (x + y) ** 3,
    "inverse_power": lambda x, y: torch.pow(1 + x.square() + y.square(), -2),
    "logaddexp": lambda x, y: torch.logaddexp(x, y),
    "logaddexp2": lambda x, y: x.logaddexp2(y),
    "softplus": lambda x, y: F.softplus(x + y, beta=1.75, threshold=3.0),
    "gelu": lambda x, y: F.gelu(x + y, approximate="tanh"),
    "selu": lambda x, y: F.selu(x - y),
    "celu": lambda x, y: F.celu(x - y, alpha=1.2),
    "hardtanh": lambda x, y: F.hardtanh(x + y, -0.25, 1.0),
    "hardswish": lambda x, y: F.hardswish(x + y),
    "hardsigmoid": lambda x, y: F.hardsigmoid(x - y),
    "threshold": lambda x, y: F.threshold(x - y, -0.1, -0.35),
    "softshrink": lambda x, y: F.softshrink(x + y, 0.125),
    "hardshrink": lambda x, y: F.hardshrink(x - y, 0.125),
    "relu6": lambda x, y: F.relu6(x - y),
}


def score_case(name, form, seed):
    g = torch.Generator().manual_seed(seed)
    grouped = form == "grouped"
    h, kv = 4, 2 if grouped else 4
    data = [
        torch.randn(shape, generator=g) * 0.5
        for shape in [(2, h, 5, 8), (2, kv, 11, 8), (2, kv, 11, 6)]
    ]
    if form == "learned":
        data.append(torch.randn(h, generator=g) * 0.25)
    if form == "additive":
        data.append(torch.randn(1, h, 5, 11, generator=g) * 0.25)
    tangents = [torch.randn(t.shape, generator=g) * 0.2 for t in data]

    def measure(device):
        dtype = torch.double if device == "cpu" else torch.float32
        xs = [x.to(device, dtype).requires_grad_() for x in data]
        dirs = [x.to(device, dtype) for x in tangents]
        q, k, v = xs[:3]
        bias = xs[-1] if form == "additive" else None

        def score(s, b, head, i, j):
            y = 0.25 * s.tanh() + (j - i) * 0.03125
            if form == "learned":
                y = y + xs[-1][head]
            if device == "cpu" and name == "hardsigmoid":
                # Native hardsigmoid_backward lacks an FP64 second derivative.
                z = s - y
                poly = torch.where(
                    z <= -3, 0.0, torch.where(z >= 3, 1.0, (z + 3.0) / 6.0)
                )
                torch.testing.assert_close(poly, F.hardsigmoid(z))
                return poly
            return MODIFIERS[name](s, y)

        def visible(b, head, i, j):
            return (j <= i + 2) & ((j + head) % 3 != 1)

        extra = form == "logsumexp"
        if device == "cpu":
            raw = q @ k.repeat_interleave(h // kv, 1).mT * 0.25
            if bias is not None:
                raw = raw + bias
            coords = torch.meshgrid(
                *(torch.arange(n) for n in raw.shape), indexing="ij"
            )
            z = score(raw, *coords)
            if form == "causal":
                z = z.masked_fill(~visible(*coords), -torch.inf)
            out = z.softmax(-1) @ v.repeat_interleave(h // kv, 1)
            if extra:
                lse = z.logsumexp(-1)
        else:
            fn = compile_attention(score, visible if form == "causal" else None)
            result = fn(q, k, v, mask=bias, scale=0.25, aux=extra)
            out = result[0] if extra else result
            if extra:
                lse = result[1][..., 0]
        loss = out.square().sum() * 0.125
        if extra:
            loss = loss + lse.square().sum() * 0.025
        first = torch.autograd.grad(loss, xs, create_graph=True)
        second = torch.autograd.grad(first, xs, grad_outputs=dirs)
        return [
            [t.detach().cpu().double() for t in group]
            for group in ((out,), first, second)
        ]

    expected = measure("cpu")
    with session("mps", _training=True):
        actual = measure("mps")
    errors = []
    for check, ref in zip(actual, expected, strict=True):
        for a, b in zip(check, ref, strict=True):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
        errors.append(
            max(float((a - b).abs().max()) for a, b in zip(check, ref, strict=True))
        )
    return dict(max_abs=errors)
