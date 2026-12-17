"""DirectVoxGO exports called through its own JIT loaders."""

import math
import torch
from common import setup, step, check, gpu

with setup("DirectVoxGO") as state:
    from lib.masked_adam import adam_upd_cuda as opt
    from lib import grid, dcvgo

    for r, name in enumerate(
        ("adam_upd", "masked_adam_upd", "adam_upd_with_perlr"), 224
    ):
        with step(state, r, "DirectVoxGO " + name, "U03") as rows:
            for shape in ((17,), (3, 11, 19), (1, 4, 8, 5, 7)):
                w, m, v = torch.randn(shape), torch.zeros(shape), torch.zeros(shape)
                W, M, V = map(gpu, (w, m, v))
                rate = torch.rand(shape) if r == 226 else 1.0
                per = (gpu(rate),) if r == 226 else ()
                errors = []
                for t in range(1, 5):
                    grad = torch.randn(shape)
                    grad.flatten()[t % 3 :: 3] = 0.0
                    g = gpu(grad)
                    getattr(opt, name)(W, g, M, V, *per, t, 0.9, 0.99, 0.01, 1e-8)
                    mask = (
                        grad != 0
                        if r == 225
                        else torch.ones_like(grad, dtype=torch.bool)
                    )
                    m = torch.where(mask, 0.9 * m + 0.1 * grad, m)
                    v = torch.where(mask, 0.99 * v + 0.01 * grad.square(), v)
                    scale = 0.01 * math.sqrt(1 - 0.99**t) / (1 - 0.9**t)
                    w = torch.where(mask, w - scale * rate * m / (v.sqrt() + 1e-8), w)
                    errors.extend(
                        [check(W, w), check(M, m), check(V, v), check(g, grad, 0, 0)]
                    )
                rows.append(dict(shape=list(shape), errors=errors))
    for r, dense in enumerate((True, False), 227):
        label = "dense" if dense else "sparse"
        with step(state, r, f"DirectVoxGO {label} total variation", "U03") as rows:
            for shape in ((1, 1, 1, 5, 3), (1, 3, 7, 9, 11), (2, 1, 4, 3, 17)):
                x, g = torch.randn(shape), torch.randn(shape)
                g.flatten()[::3] = 0
                X, G = gpu(x), gpu(g)
                grid.total_variation_cuda.total_variation_add_grad(
                    X, G, 0.5, 0.75, 0.5, dense
                )
                update = torch.zeros_like(x)
                for axis, weight in zip((2, 3, 4), (0.5, 0.75, 0.5)):
                    delta = x.diff(dim=axis).clamp(-1, 1) * (weight / 6.0)
                    update.narrow(axis, 0, x.size(axis) - 1).sub_(delta)
                    update.narrow(axis, 1, x.size(axis) - 1).add_(delta)
                if not dense:
                    update[g == 0] = 0
                rows.append(
                    dict(
                        shape=list(shape),
                        errors=[check(G, g + update), check(X, x, 0, 0)],
                    )
                )
    ub = dcvgo.ub360_utils_cuda
    with step(state, 229, "DirectVoxGO ray distance mask", "U03") as rows:
        for shape in ((3, 13), (257, 7), (513, 39)):
            x = torch.randint(0, 8, shape).float() / 8
            out = ub.cumdist_thres(gpu(x), 1.0)
            accum = torch.zeros(shape[0])
            mask = []
            for d in x.T:
                accum += d
                mask.append(accum > 1.0)
                accum[mask[-1]] = 0
            assert out.dtype == torch.bool
            rows.append(
                dict(
                    shape=list(shape),
                    errors=[check(out.float(), torch.stack(mask, 1).float(), 0, 0)],
                )
            )
    render = grid.render_utils_cuda
    for r, name in enumerate(
        (
            "raw2alpha",
            "raw2alpha_nonuni",
            "raw2alpha_backward",
            "raw2alpha_nonuni_backward",
        ),
        230,
    ):
        with step(state, r, "DirectVoxGO " + name, "U03") as rows:
            for size in (17, 513, 4099):
                x = torch.randn(size) * 2
                e = (x - 0.5).exp()
                interval = torch.rand(size) + 0.1 if "nonuni" in name else 0.25
                value = gpu(interval) if torch.is_tensor(interval) else interval
                if name.endswith("backward"):
                    g = torch.randn(size)
                    ref = e.clamp_max(1e10) * (1 + e) ** (-interval - 1) * interval * g
                    errors = [check(getattr(render, name)(gpu(e), gpu(g), value), ref)]
                else:
                    E, A = getattr(render, name)(gpu(x), -0.5, value)
                    errors = [check(E, e), check(A, 1 - (1 + e) ** (-interval))]
                rows.append(dict(shape=[size], errors=errors))
