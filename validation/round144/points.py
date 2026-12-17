"""PV-CNN unmodified JIT backend. CPU scatter and grid_sample controls."""

import torch
from common import setup, step, gpu, check


def run(m, r, b, n, c):
    k = 7
    x = torch.randn(b, c, n)
    points = torch.rand(b, 3, n)
    centers = torch.rand(b, 3, 11)
    if r in (144, 145):
        ids = torch.randint(n, (b, 11) if r == 144 else (b, 11, k), dtype=torch.int32)
        gather = r == 144
        f = m.gather_features_forward if gather else m.grouping_forward
        g = m.gather_features_backward if gather else m.grouping_backward
        idx = ids.long().reshape(b, 1, -1).expand(-1, c, -1)
        ref = x.gather(2, idx).reshape(b, c, *ids.shape[1:])
        dy = torch.randn_like(ref)
        dx = torch.zeros_like(x).scatter_add_(2, idx, dy.flatten(2))
        return [check(f(gpu(x), gpu(ids)), ref), check(g(gpu(dy), gpu(ids), n), dx)]
    if r == 146:
        radius = 0.4
        dist = (centers[:, :, :, None] - points[:, :, None, :]).square().sum(1)
        out = torch.zeros(b, 11, k, dtype=torch.int32)
        for i in range(b):
            for j in range(11):
                pos = torch.where(dist[i, j] < radius**2)[0][:k]
                if pos.numel():
                    out[i, j].fill_(pos[0].item())
                    out[i, j, : len(pos)] = pos.int()
        return [check(m.ball_query(gpu(centers), gpu(points), radius, k), out)]
    size = 4
    if r == 147:
        coords = (points * size).int()
        idx = (coords[:, 0] * size + coords[:, 1]) * size + coords[:, 2]
        out, ind, count = m.avg_voxelize_forward(gpu(x), gpu(coords), size)
        indices = idx.long()[:, None, :].expand_as(x)
        cnt = torch.zeros(b, size**3, dtype=torch.int32).scatter_add_(
            1, idx.long(), torch.ones_like(idx)
        )
        mean = torch.zeros(b, c, size**3).scatter_add_(2, indices, x) / cnt[
            :, None
        ].clamp_min(1)
        dy = torch.randn_like(mean)
        dx = (dy / cnt[:, None].clamp_min(1)).gather(2, indices)
        return [
            check(ind, idx),
            check(count, cnt),
            check(out, mean),
            check(m.avg_voxelize_backward(gpu(dy), ind, count), dx),
        ]
    if r == 148:
        coords = points * (size - 1)
        coords[:, :, 0] = size - 1
        with torch.inference_mode(False), torch.enable_grad():
            a = torch.randn(b, c, size, size, size, requires_grad=True)
            grid = (2 * coords.flip(1).transpose(1, 2) / (size - 1) - 1).reshape(
                b, 1, 1, n, 3
            )
            ref = torch.nn.functional.grid_sample(a, grid, align_corners=True).reshape(
                b, c, n
            )
            dy = torch.randn_like(ref)
            dx = torch.autograd.grad(ref, a, dy)[0].flatten(2)
        out, ids, w = m.trilinear_devoxelize_forward(
            size, True, gpu(coords), gpu(a.flatten(2))
        )
        plain = m.trilinear_devoxelize_forward(
            size, False, gpu(coords), gpu(a.flatten(2))
        )[0]
        return [
            check(out, ref),
            check(plain, ref),
            check(m.trilinear_devoxelize_backward(gpu(dy), ids, w, size), dx),
        ]
    if r == 149:
        a = x[:, :, :11].contiguous()
        d = (points[:, :, :, None] - centers[:, :, None, :]).square().sum(1)
        weights, ids = d.topk(3, largest=False)
        weights = weights.clamp(1e-10, 1e10).reciprocal()
        weights = weights / weights.sum(2, keepdim=True)
        index = ids.flatten(1)[:, None, :].expand(-1, c, -1)
        ref = (a.gather(2, index).view(b, c, n, 3) * weights[:, None]).sum(3)
        dy = torch.randn_like(ref)
        dx = torch.zeros_like(a).scatter_add_(
            2, index, (dy[:, :, :, None] * weights[:, None]).flatten(2)
        )
        y, i, w = m.three_nearest_neighbors_interpolate_forward(
            gpu(points), gpu(centers), gpu(a)
        )
        return [
            check(y, ref),
            check(i, ids.transpose(1, 2).int()),
            check(w, weights.transpose(1, 2)),
            check(
                m.three_nearest_neighbors_interpolate_backward(gpu(dy), i, w, 11), dx
            ),
        ]
    raise ValueError(r)


with setup("pvcnn") as state:
    from modules.functional.backend import _backend as m

    for r, name in enumerate(
        [
            "gather and scatter",
            "grouped neighborhoods",
            "radius query",
            "average voxelization",
            "trilinear devoxelization",
            "three-neighbor interpolation",
        ],
        144,
    ):
        with step(state, r, "PVCNN " + name, "U03") as rows:
            for b, n, c in ((1, 29, 3), (2, 129, 13), (2, 513, 7)):
                rows.append(dict(shape=[b, n, c], errors=run(m, r, b, n, c)))
