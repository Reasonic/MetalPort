"""Execute the eight remaining holdout failures with two or more launch configurations."""

import torch


def probes(large):
    b, x, y = (
        large[:3] if isinstance(large, tuple) else (11, 35, 28) if large else (3, 4, 3)
    )
    a = torch.randn(b, x)
    z = torch.randn(b, y)
    out = torch.randn(b, x + y)
    dims = (((out.numel() + 31) // 32,), (32,))
    yield 118, [x, a, y, z, b, out], {5: torch.cat([a, z], 1)}, *dims
    yield 66, [x, a, y, z, b, out], {1: a + out[:, :x], 3: z + out[:, x:]}, *dims
    d = torch.randn(out.numel(), dtype=torch.float64)
    lo, hi = -0.1234567890123, 0.1234567890123
    d[:4] = torch.tensor(
        [lo + 1e-14, hi - 1e-14, lo - 1e-14, hi + 1e-14], dtype=d.dtype
    )
    yield (
        145,
        [
            d.numel(),
            d.view(torch.int64),
            torch.zeros_like(d, dtype=torch.int64),
            lo,
            hi,
        ],
        {2: d.clamp(lo, hi).view(torch.int64)},
        *dims,
    )
    for i in (19, 132, 160, 164):
        stride = x + 3
        matrix = torch.randn(b, stride)
        table = tuple(torch.randn(x) if r % 3 else None for r in range(b))
        if i in (19, 164):
            src = table
            dst = matrix
            gold = matrix.clone()
            for r, item in enumerate(table):
                if i == 19:
                    gold[r, :x] = 0 if item is None else item
                elif item is not None:
                    gold[r, :x] += item * 0.75
        else:
            src = matrix
            dst = table
            gold = tuple(
                None
                if item is None
                else (matrix[r, :x] if i == 132 else item + 0.75 * matrix[r, :x])
                for r, item in enumerate(table)
            )
        alpha = [0.75] if i in (160, 164) else []
        shape = torch.tensor([b, x, stride], dtype=torch.int32)
        yield (
            i,
            [*alpha, dst, src, shape],
            {len(alpha): gold},
            ((x + 7) // 8, (b + 3) // 4),
            (8, 4),
        )
    samples = 4
    index = torch.randint(0, y, (b, samples))
    val = torch.stack([index, torch.zeros_like(index)], -1).float()
    grad = torch.randn(b, samples)
    weights = torch.randn(y, x)
    for mode in (1, 2, 2**32 + 1):
        grid = (min(b, 4),)
        block = (8 if mode in (1, 2) else 1,)
        if mode == 1:
            answer = -(weights[index] * grad[:, :, None]).sum(1)
        elif mode == 2:
            answer = torch.zeros_like(weights).index_add_(
                0, index.flatten(), (-grad[:, :, None] * a[:, None]).reshape(-1, x)
            )
        else:
            answer = torch.zeros(y).index_add_(0, index.flatten(), -grad.flatten())
        yield (
            58,
            [val, b, samples, a, x, weights, grad, torch.zeros_like(answer), mode],
            {7: answer},
            grid,
            block,
        )
