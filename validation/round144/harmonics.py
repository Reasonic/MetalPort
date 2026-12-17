"""Stable DreamFusion's packaged extension vs a differentiable harmonic recurrence."""

import torch
import math
from common import setup, step, gpu, check


def basis(src, degree):
    x, y, z = src.double().unbind(1)
    out = [None] * (degree * degree)
    u = torch.ones_like(x)
    v = torch.zeros_like(y)
    for m in range(degree):
        if m:
            u, v = (-(2 * m - 1) * item for item in (u * x - v * y, u * y + v * x))
        prev = torch.zeros_like(z)
        cur = torch.ones_like(z)
        for level in range(m, degree):
            factor = math.sqrt(
                (2 * level + 1)
                * math.factorial(level - m)
                / (4 * math.pi * math.factorial(level + m))
                * (1 if m == 0 else 2)
            )
            out[level * level + level + m] = factor * u * cur
            if m:
                out[level * level + level - m] = factor * v * cur
            prev, cur = (
                cur,
                ((2 * level + 1) * z * cur - (level + m) * prev) / (level + 1 - m),
            )
    return torch.stack(out, 1).float()


with setup("stable-dreamfusion") as state:
    from shencoder import SHEncoder, sphere_harmonics

    ext = sphere_harmonics._backend
    for r, task in [
        (161, "optional null output"),
        (162, "optional Jacobian"),
        (163, "backward contraction"),
    ]:
        with step(state, r, "Stable DreamFusion SH " + task, "U03") as rows:
            for d in (1, 2, 3, 4, 5, 6, 7, 8) if r == 161 else (2, 3, 4, 5):
                with torch.inference_mode(False), torch.enable_grad():
                    x = torch.nn.functional.normalize(
                        torch.randn(33, 3)
                    ).requires_grad_()
                    gold = basis(x, d)
                    dy = torch.randn_like(gold)
                    if r != 161:
                        dx = torch.autograd.grad(gold, x, dy, retain_graph=True)[0]
                        jac = torch.stack(
                            [
                                torch.autograd.grad(v.sum(), x, retain_graph=True)[0]
                                for v in gold.unbind(1)
                            ],
                            -1,
                        )
                a = gpu(x)
                if r == 161:
                    y = SHEncoder(degree=d)(a)
                    errors = [check(y, gold)]
                else:
                    y = torch.zeros_like(gold, device="mps")
                    j = torch.zeros(33, 3 * d * d, device="mps")
                    ext.sh_encode_forward(a, y, 33, 3, d, j)
                    errors = [check(y, gold), check(j, jac.flatten(1))]
                    if r == 163:
                        result = torch.zeros_like(a)
                        ext.sh_encode_backward(gpu(dy), a, 33, 3, d, j, result)
                        errors.append(check(result, dx))
                rows.append(dict(degree=d, errors=errors))
