"""Original BEVDepth Python, C++ and CUDA with independent scatter references."""

import torch
from common import setup, step, gpu, check


def case(fn, train, half, b, h, w, c):
    dtype = torch.float16 if half else torch.float32
    shape = (b, 2, 3, h, w)
    xyz = torch.randint(-1, 7, (*shape, 3), dtype=torch.int32)
    xyz[..., 2].remainder_(3)
    xyz[..., 0, 0, :] = 1
    x, y, z = xyz.unbind(-1)
    keep = (x >= 0) & (x < 6) & (y >= 0) & (y < 5) & (z < 2)

    # Dyadic inputs make the half collision cases independent of sum order.
    def rand(*s):
        return (torch.randint(-4, 5, s) / 8 if half else torch.randn(*s)).to(dtype)

    if train:
        values = rand(*shape, c)
        args = [values]
    else:
        depth = rand(*shape)
        context = rand(b * 2, c, h, w)
        args = [depth, context]
        values = (
            depth[..., None]
            * context.view(b, 2, c, h, w).permute(0, 1, 3, 4, 2)[:, :, None]
        )
    idx = (x + 6 * y + 30 * torch.arange(b)[:, None, None, None, None])[keep].long()
    gold = torch.zeros(b * 30, c).index_add(0, idx, values[keep].float()).to(dtype)
    out = fn(gpu(xyz), *map(gpu, args), [6, 5, 2])
    return dict(
        shape=list(shape) + [c],
        error=check(
            out,
            gold.reshape(b, 5, 6, c).permute(0, 3, 1, 2),
            atol=0 if half else 3e-5,
            rtol=0 if half else 3e-5,
        ),
    )


with setup("BEVDepth") as state:
    from bevdepth.ops.voxel_pooling_train import voxel_pooling_train
    from bevdepth.ops.voxel_pooling_inference import voxel_pooling_inference

    for r in range(151, 155):
        training = r % 2 == 1
        half = r >= 153
        fn = voxel_pooling_train if training else voxel_pooling_inference
        name = ("point pooling" if training else "depth and context pooling") + (
            " FP16" if half else " FP32"
        )
        with step(state, r, "BEVDepth " + name, "U03" if not half else "U01") as rows:
            for dims in ((1, 3, 7, 4), (2, 5, 7, 32), (2, 8, 8, 66)):
                rows.append(case(fn, training, half, *dims))
