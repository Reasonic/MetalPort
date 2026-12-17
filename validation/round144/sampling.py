"""PV-CNN FPS on both sides of the 3072-point shared cache."""

import torch
from common import setup, step, gpu, check

with setup("pvcnn") as state:
    from modules.functional.backend import _backend as m

    with step(state, 150, "PVCNN farthest-point sampling", "U01") as rows:
        for n in (79, 3072, 3511):
            b = 2
            coords = torch.randn(b, 3, n)
            if n > 3072:
                coords[:, :, -1] = 100
            chosen = torch.zeros(b, 9, dtype=torch.long)
            dist = torch.full((b, n), float("inf"))
            for j in range(1, chosen.size(1)):
                center = coords[torch.arange(b), :, chosen[:, j - 1]]
                dist = dist.minimum((coords - center[:, :, None]).square().sum(1))
                chosen[:, j] = dist.argmax(-1)
            result = m.furthest_point_sampling(gpu(coords), chosen.shape[1])
            rows.append(dict(n=n, error=check(result, chosen.int())))
