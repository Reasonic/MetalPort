"""Recheck the half specialization rejected in round 141."""

import torch
from common import setup, step, gpu, check

with setup("torchsparse") as state:
    import torchsparse.backend as m

    with step(
        state, 156, "TorchSparse half scatter and interpolation gradients", "U03"
    ) as rows:
        for n, c in [(32, 5), (128, 8), (512, 13)]:
            x = torch.randint(-4, 5, (n, c)).half() / 8
            idx = torch.arange(n, dtype=torch.int32) % 16
            cnt = torch.bincount(idx, minlength=17).int()
            out = m.voxelize_forward_cuda(gpu(x), gpu(idx), gpu(cnt))
            mean = torch.zeros(17, c).index_add(0, idx, x.float()) / cnt[
                :, None
            ].clamp_min(1)
            ids = torch.randint(0, 17, (n, 8), dtype=torch.int32)
            w = torch.full((n, 8), 0.125, dtype=torch.half)
            ref = torch.zeros(17, c).index_add(
                0, ids.flatten(), (x.float()[:, None, :] * w[:, :, None]).reshape(-1, c)
            )
            g = m.devoxelize_backward_cuda(gpu(x), gpu(ids), gpu(w), 17)
            rows.append(
                dict(
                    shape=[n, c],
                    errors=[check(out, mean.half(), 0, 0), check(g, ref.half(), 0, 0)],
                )
            )
