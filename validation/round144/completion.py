"""PoinTr point completion losses and differentiable voxel grids."""

from common import setup, step, gpu, check
import torch
from itertools import product


def case(m, r, b, n, s):
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.rand(b, n, 3, requires_grad=True)
        if r == 157:
            z = torch.rand(b, s, 3, requires_grad=True)
            d = (x[:, :, None] - z[:, None]).square().sum(-1)
            a, i = d.min(2)
            v, j = d.min(1)
            da, dv = torch.randn_like(a), torch.randn_like(v)
            dx, dz = torch.autograd.grad((a, v), (x, z), (da, dv))
        elif r == 158:
            size = 6
            x = x.detach() * size
            t = torch.randn(b, 5, size, size, size, requires_grad=True)
            corners = torch.tensor(list(product(range(1 - s, 1 + s), repeat=3)))
            cells = x.floor().long()[:, :, None] + corners
            good = ((cells >= 0) & (cells < size)).all(-1)
            idx = (
                (cells * torch.tensor([size**2, size, 1]))
                .sum(-1)
                .masked_fill(~good, -1)
            )
            gold = (
                t.flatten(2).transpose(1, 2)[torch.arange(b)[:, None, None], idx]
                * good[..., None]
            )
            dy = torch.randn_like(gold)
            dt = torch.autograd.grad(gold, t, dy)[0]
        elif r == 159:
            x = x * (s - 1) - s // 2
            pts = x + s // 2
            cells = pts.floor().long()[:, :, None] + torch.tensor(
                list(product([0, 1], repeat=3))
            )
            idx = (cells * torch.tensor([s**2, s, 1])).sum(-1)
            w = 1 - (pts[:, :, None] - cells).abs()
            gold = torch.zeros(b, s**3).scatter_add(
                1, idx.flatten(1), w.prod(-1).flatten(1)
            )
            dy = torch.randn_like(gold)
            dx = torch.autograd.grad(gold, x, dy)[0]
        else:
            grid = torch.rand(b, s**3, requires_grad=True)
            centers = torch.tensor(list(product(range(1, s), repeat=3)))
            cells = centers[:, None] - torch.tensor(list(product([0, 1], repeat=3)))
            ids = (cells * torch.tensor([s**2, s, 1])).sum(-1)
            w = grid[:, ids]
            gold = torch.zeros(b, s**3, 3)
            gold[:, ids[:, 0]] = (w[..., None] * (cells - s // 2)).sum(2) / w.sum(
                2, keepdim=True
            )
            dy = torch.randn_like(gold)
            grad = torch.autograd.grad(gold, grid, dy)[0]
    if r == 157:
        o, p, ii, jj = m.forward(gpu(x), gpu(z))
        u, h = m.backward(gpu(x), gpu(z), ii, jj, gpu(da), gpu(dv))
        return [
            check(o, a),
            check(p, v),
            check(ii, i.int()),
            check(jj, j.int()),
            check(u, dx),
            check(h, dz),
        ]
    if r == 158:
        y, index = m.forward(size, s, gpu(x), gpu(t))
        p, dt2 = m.backward(size, s, gpu(dy), index)
        return [
            check(y, gold),
            check(index, idx.int()),
            check(p, torch.zeros_like(x)),
            check(dt2, dt),
        ]
    if r == 159:
        y, weights, index = m.forward(
            *([-float(s // 2), float(s // 2 - 1)] * 3), gpu(x)
        )
        return [
            check(y, gold),
            check(weights, w),
            check(index, idx.int()),
            check(m.backward(weights, index, gpu(dy)), dx),
        ]
    y = m.rev_forward(s, gpu(grid))
    return [check(y, gold), check(m.rev_backward(y, gpu(grid), gpu(dy)), grad)]


with setup("PoinTr") as state:
    from extensions.chamfer_dist import chamfer
    from extensions.cubic_feature_sampling import cubic_feature_sampling
    from extensions.gridding import gridding

    for r, (m, topic, dims) in enumerate(
        [
            (
                chamfer,
                "bidirectional Chamfer distance",
                [(1, 29, 35), (2, 49, 105), (1, 33, 517)],
            ),
            (cubic_feature_sampling, "cubic feature sampling", [(1, 9, 1), (2, 37, 2)]),
            (gridding, "point gridding", [(1, 31, 4), (2, 131, 8)]),
            (gridding, "reverse gridding", [(1, 9, 4), (2, 9, 8)]),
        ],
        157,
    ):
        with step(state, r, "PoinTr " + topic, "U03") as rows:
            for shape in dims:
                rows.append(dict(shape=shape, errors=case(m, r, *shape)))
