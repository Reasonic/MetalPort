"""Independent CPU oracles for the locked CuPy entry points."""

import torch
from torch.nn import functional as F
from metalport import cupy_ops as cp


def raw(case, seed, compare):
    op = cp.RawKernel(case["src"], case["name"])
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=gen)

    def indices(*shape):
        return torch.randint(0, n, shape, generator=gen, dtype=torch.int32)

    def launch(args, outputs, grid=(1,), block=(128,)):
        device = tuple(a.contiguous().to("mps") if isinstance(a, torch.Tensor) else a for a in args)
        op(grid, block, tuple(cp.asarray(a) if isinstance(a, torch.Tensor) else a for a in device))
        return max(
            compare(a, outputs.get(i, args[i]))
            for i, a in enumerate(device)
            if isinstance(a, torch.Tensor)
        )

    def out(*shape):
        return torch.full(shape, -10.25)

    k = case["recipe"]
    n = 128 if k in (0, 1, 3, 6, 8, 19) else 113
    x, y, z = rand(n), rand(n), out(n)
    if k in (0, 3, 4):
        return (
            launch([x], {0: 2 * x})
            if k != 4
            else launch(
                [y.repeat(10)], {0: torch.cat([y.repeat(10)[:1024] * 2, y.repeat(10)[1024:]])}, (9,)
            )
        )
    if k == 1:
        return launch([x, 0.25], {0: x + 0.25})
    if k in (6, 8, 11, 14, 20):
        return launch([x, y, z] + ([] if k == 8 else [n]), {2: x + y})
    if k == 7:
        return launch([x, z, n], {1: 2 * x + 1})
    if k in (9, 21):
        return launch([x, y, 0.75, n], {1: 0.75 * x + y})
    if k == 10:
        return launch([x, 0.25, 0.125, n], {0: x * 0.25 + 0.125})
    if k in (12, 32):
        return launch([x, z, n], {1: x + 1})
    if k == 13:
        return launch([z, x, n], {0: x.square()})
    if k == 19:
        a = x.abs() + 0.01
        return launch([z, a, 2], {0: 20 * (a / 2).log10()})
    if k == 23:
        return launch([x, z, 0.125, n], {1: x + 0.125})
    if k == 25:
        image = rand(n, 4)
        gold = image.clone()
        gold[:, 3] = 0.9
        return launch([image, n, 1], {0: gold})
    if k == 26:
        return launch([x, z, n], {1: F.gelu(2 * x + 1) * x.sigmoid()})
    if k == 27:
        return launch([x, z, n], {1: torch.ones(n)})
    if k == 28:
        tid = torch.arange(128, dtype=torch.float32)
        return launch([out(256), 3], {0: torch.cat([tid, tid * 8])})
    if k == 29:
        return launch([x, y, z, n], {2: x * y + x * 0.1})
    if k == 31:
        a = rand(n, 9)
        return launch([a, n, 9, 3, z], {4: a.norm(p=3, dim=1)})
    if k == 33:
        points = torch.stack([x, y], 1)
        return launch(
            [x, y, out(n, n), n],
            {2: torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")},
            (15, 15),
            (8, 8),
        )
    if k == 34:
        a, b = indices(128, 5), rand(128, 5)
        order = rand(128, 5).argsort(1)
        return launch(
            [a, torch.zeros_like(a), b, out(128, 5), order.int(), 5],
            {1: a.gather(1, order), 3: b.gather(1, order)},
        )
    if k == 38:
        a, b = y.abs(), rand(n).abs() + 0.1
        return launch([x, a, b, n, 0.5, 0.01], {0: (x * (a / b).clamp_min(0.01).sqrt()).relu()})
    if k == 42:
        a, b = rand(7), rand(5, 7, 32)
        return launch([a, b, out(5, 32), 5, 7, 32], {2: a @ b}, (5,), (32,))
    m, w, d = 17, 19, 7
    a, b, c = rand(m, d), rand(d, w), out(m, w)
    grid, block = (3, 3), (8, 8)
    if k == 24:
        return launch([a, b, c, m, w, d], {2: a @ b}, (1, m), (32,))
    if k == 36:
        a, b = rand(m, 3), rand(w, 3)
        return launch([a, b, 3, m, w, c], {5: torch.cdist(a, b).square()}, grid, block)
    if k == 37:
        return launch([a, b, c, m, w, d, 2], {2: (a @ b) * 2}, grid, block)
    if k == 44:
        a, b, u, v = rand(m, w), rand(m, w), rand(m), rand(w)
        t = a + u[:, None] + v - x[0]
        plan = (2 * t - a - 0.25 * (b + 0.125 * t)).relu()
        return launch(
            [a, c, b, u, v, x[:1], m, w, 0.25, 0.125], {0: a + plan - t, 1: plan}, grid, block
        )
    if k == 45:
        a = rand(m, w, 3)
        return launch([a, out(m, w, 3), m, w], {1: a.flip(-1)}, (*grid, 3), block)
    row = torch.arange(n + 1, dtype=torch.int32) * 3
    col = indices(n, 3)
    val = rand(n, 3)
    if k == 46:
        h = rand(n, d)
        return launch(
            [row, col, val, h, out(n, d), n, d], {4: (val[:, :, None] * h[col]).sum(1)}, (n,), (32,)
        )
    if k == 47:
        return launch([n, row, col, val, x, out(n, 3)], {5: -x[:, None] * val * x[col]})
    if k == 48:
        data = rand(12, w)
        expected = out(12, w)
        for i in range(12):
            offset = (i % 4 + 1) // 2
            base = i // 4 * 4 + i % 4 // 2
            expected[i, : w - offset] = data[base, : w - offset] + data[base + 2, offset:]
        return launch([data, out(12, w), 0, w, 4, 12, w], {1: expected})
    if k == 50:
        data = rand(n, w)
        p = indices(n) % w
        mins = []
        for line, j in zip(data, p.tolist()):
            start = torch.where(line[:j] > line[j])[0]
            mins.append(line[int(start[-1]) + 1 if len(start) else 0 : j + 1].min())
        return launch(
            [data, torch.arange(n, dtype=torch.int32), p, n, z, w], {4: torch.stack(mins)}
        )
    if k == 51:
        image = rand(1, 3, 11, 9)
        ref = F.interpolate(image, (m, w), mode="nearest")
        return launch(
            [out(m, w, 3), image[0].permute(1, 2, 0), 9, 11, w, m, 3],
            {0: ref[0].permute(1, 2, 0)},
            grid,
            block,
        )
    if k == 55:
        a = rand(n, w)
        times = torch.arange(1, w + 1, dtype=torch.float32)
        ref = torch.stack([torch.diff(times[line > 0], prepend=torch.zeros(1)).max() for line in a])
        return launch([a, times, z, w, n], {2: ref})
    if k == 56:
        # Solve the monotone cubic by bisection, independent of the kernel's Newton iteration.
        eta = x.abs() + 0.1
        lo, hi = torch.zeros(n), torch.full((n,), 10.0)
        for _ in range(30):
            t = (lo + hi) / 2
            cond = 0.5 * t**3 + 2 * (eta + 0.5) * t < 2 * y.abs()
            lo, hi = torch.where(cond, t, lo), torch.where(cond, hi, t)
        return launch(
            [0.5, eta, y, z, out(n), n, 10], {3: eta + 0.25 * t * t, 4: y - 0.5 * t * y.sign()}
        )
    if k == 57:
        return launch([val, col, row, x, n], {0: F.normalize(val * x[col], dim=1)})
    if k == 58:
        a, inv = rand(n, d), indices(n)
        inv[::5] = 0
        return launch([a, inv, out(n, d), n, d, 0], {2: a[inv] * (inv != 0)[:, None]}, (7,))
    if k == 59:
        v = rand(4, 2, n)
        ref = (torch.stack([x, y]) + (v.sum(0) + v[1:3].sum(0)) / 24) % 2
        return launch(
            [x, y, *v.flatten(0, 1), z, out(n), n, 0.25, 2.0, 2.0], {10: ref[0], 11: ref[1]}
        )
    if k == 60:
        image = rand(m, w)
        ref = F.pad(image, (2, 2), mode="replicate").unfold(1, 5, 1).mean(-1)
        return launch([image, c, w, m, 2], {1: ref}, grid, block)
    if k == 67:
        r = x * 2 + 1
        coef = rand(5, 4, d)
        t = (r - 0.1) * 0.75
        ix = t.floor().long().clamp(0, 4)
        power = torch.stack([(t - ix) ** j for j in range(4)], 1)
        return launch(
            [r, coef, out(n, d), 0.1, 0.75, 5, d, n],
            {2: (power[:, :, None] * coef[ix]).sum(1)},
            (7,),
        )
    if k == 68:
        r, theta, weight = rand(d), rand(d), rand(n, d)
        f = lambda t: (3 * t.cos().square() - 1) / 2
        return launch(
            [x, y, r, theta, weight, z, d, n],
            {5: (weight * (1 + 2 * f(theta) * f(y)[:, None]) * r).sum(1)},
        )
    if k == 69:
        a, b, c, rhs = rand(n, d) * 0.1, rand(n, d).abs() + 2, rand(n, d) * 0.1, rand(n, d)
        mat = torch.diag_embed(b) + torch.diag_embed(a[:, 1:], -1) + torch.diag_embed(c[:, :-1], 1)
        ref = torch.linalg.solve(mat, rhs[..., None]).squeeze(-1)
        upper = c.clone()
        upper[:, 0] /= b[:, 0]
        for j in range(1, d):
            upper[:, j] /= b[:, j] - a[:, j] * upper[:, j - 1]
        return launch([a, b, c, rhs, out(n, d), out(n, d), n, d, d, 1], {4: ref, 5: upper})
    if k == 70:
        windows = x.unfold(0, 13, 1)
        ref = z.clone()
        ref[6:-6] = (windows[:, :4] + windows[:, -4:]).sum(1) * 0.25
        return launch([x, x.cumsum(0), z, n, 8, 2.0, 2, 4], {2: ref})
    if k == 73:
        x = rand(2, 3, 5, 7)
        pads = (1, 0, 0, 1, 1, 2, 2, 1)
        ref = x
        for j in range(4):
            ref = ref.index_select(
                j, torch.arange(-pads[2 * j], x.shape[j] + pads[2 * j + 1]) % x.shape[j]
            )
        ints = lambda v: torch.tensor(v, dtype=torch.int32)
        return launch(
            [x, ints(pads), ints(x.shape), out(*ref.shape), ints(ref.shape), ints([ref.numel()])],
            {3: ref},
            (4,),
        )
    if k == 75:
        spikes = (x + y >= 0.5).float()
        return launch(
            [x, torch.tensor([0.5]), z, y, torch.tensor([n], dtype=torch.int32)],
            {2: spikes, 3: x + y - spikes * 0.5},
        )
    raise ValueError("Missing CuPy reference")
