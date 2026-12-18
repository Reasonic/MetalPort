"""Independent PyTorch CPU calculations for additional KernelBench extension wrappers."""

import torch
from torch.nn import functional as F

rand = torch.randn


def extra(n, rectangular=False):
    x = rand(7, n)
    for ids, ref in [
        ((55, 115), x.softmax(1)),
        ((76, 166, 173), x.sigmoid()),
        ((165, 199), x.relu()),
        ((88,), x.cumsum(1)),
        ((167, 176, 181), F.silu(x)),
        ((169, 178, 182, 190, 194), F.gelu(x, approximate="tanh")),
        ((179, 184), F.softsign(x)),
        ((186, 192), F.softplus(x)),
    ]:
        for i in ids:
            yield i, [x], ref
    for i in (66, 164):
        yield i, [x, 0.625], x * 0.625
    for i in (193, 198):
        yield i, [x, 0.125], F.leaky_relu(x, 0.125)
    yield 170, [x, 0.5], F.elu(x, 0.5)
    yield 71, [x, 1], x.cumprod(1)
    yield 156, [x, 1], x.log_softmax(1)

    m, k, p = (16, 16, 16) if n % 3 else (32, 32, 32)
    square_m = m
    if rectangular:
        m, k, p = (17, 23, 11) if n % 3 else (7, 16, 19)
    a, b = rand(m, k) * 0.25, rand(k, p) * 0.25
    for i in (
        8,
        23,
        31,
        46,
        68,
        81,
        101,
        111,
        130,
        132,
        133,
        150,
        168,
        172,
        174,
        177,
        183,
        191,
        197,
    ):
        if i == 197 and rectangular:
            # The tall-skinny kernel fixes the output column count to M.
            right = rand(k, m)
            yield i, [a, right], a @ right
        elif i in (31, 101, 174) and rectangular:
            sq = rand(square_m, square_m) * 0.25
            yield i, [sq, sq.clone()], sq @ sq
        else:
            yield i, [a, b], a @ b
    at, bt = (a.T.contiguous(), b.T.contiguous()) if rectangular else (a, b)
    for i in (125, 175, 188):
        yield i, [at, b], at.T @ b
    yield 86, [a, bt], a @ bt.T
    yield 128, [at, bt], at.T @ bt.T
    left, right = (rand(2, square_m, square_m) * 0.25) if rectangular else (a, b)
    for i in (75, 189, 195):
        sym1 = left + left.T
        sym2 = right + right.T
        yield i, [sym1, sym2] + ([square_m] if i == 189 else []), sym1 @ sym2
    for i in (54, 180, 187):
        yield i, [left.triu(), right.triu()], left.triu() @ right.triu()
    v = rand(m)
    for i in (131, 185, 196):
        yield i, [v, a], v[:, None] * a
    for i in (29, 100, 171):
        # The float4 loop has no scalar epilogue. Exercise its rejected
        # tail separately in extension_edges.
        matrix = F.pad(a, (0, (-k) % 4)) if i == 29 else a
        col = (rand(matrix.size(1)) if rectangular else v)[:, None]
        out = matrix @ col
        yield i, [matrix, col], out
    u = rand(2, m, k) * 0.25
    v = rand(2, k, p) * 0.25
    yield 136, [u, v], u @ v
    for i in (13, 51, 65, 117, 163):
        yield i, [u, b], u @ b
    t = rand(2, 3, m, k) * 0.25
    for i in (89, 94):
        yield i, [t, b], t @ b

    yield from controls(n)


def controls(n):
    x, y, t = rand(3, 4, n)
    cls = torch.randint(n, (4,))
    for i in (4, 154):
        yield i, [x, cls], F.cross_entropy(x, cls)
    mask = y > 0
    for i in (5, 44, 116, 124, 127, 158):
        # One implementation calls its row length "dim".
        yield (
            i,
            [x, mask] + ([] if i == 44 else [n if i == 116 else 1]),
            (x * mask).cumsum(1),
        )
    a = rand(3, 7, n)
    for i in (7, 17):
        yield i, [a, 1], a.argmin(1)
    yield 122, [a, 1], a.argmax(1)
    yield 10, [x, y], F.smooth_l1_loss(x, y, reduction="none")
    for i in (14, 40, 67, 91, 153, 155):
        yield i, [x], F.normalize(x, p=2, dim=1)
    for i in (50, 74, 78, 84, 112):
        yield i, [x], F.normalize(x, p=1, dim=1)
    for i in (33, 83):
        yield i, [a, 1], a.prod(1)
    yield 37, [a, 1], a.mean(1)
    yield 39, [a, 1], a.amax(1)
    for i in (92, 135):
        yield i, [a, 1], a.sum(1, keepdim=True)
    yield 144, [a, 1, 3 * n, 3, n, n * 7, 1, n, 7], a.amax(1)
    yield 57, [x], x.cumsum(1)
    yield 72, [x], x / x.norm()
    cos = F.cosine_similarity(x, y, dim=1)
    yield 36, [x, y], cos
    yield 73, [x, y, n], cos
    yield 93, [x, y], cos
    yield 110, [x, y], 1 - cos
    for i in (47, 62, 129):
        p = x.softmax(1)
        q = y.softmax(1)
        yield i, [p, q], F.kl_div(p.log(), q, reduction="batchmean")
    for i in (90, 98, 114):
        a, b, c = rand(3, 3, 4096) * 0.1 if i == 114 else (x, y, t)
        yield (
            i,
            [a, b, c, 0.5],
            ((a - b).norm(dim=1) - (a - c).norm(dim=1) + 0.5).relu().mean(),
        )
    yield 121, [x, y.sign()], (1 - x * y.sign()).relu().mean()
    inp = rand(2, 4, 5, 7)
    g, b, m, v = rand(4, 4)
    v = v.abs() + 0.25
    eps = 1e-5
    bn = F.batch_norm(inp, m, v, g, b, training=False, eps=eps)
    for i in (20, 70):
        yield i, [inp], F.instance_norm(inp)
    for i in (25, 118):
        yield i, [inp, g, b, m, v, eps], bn
    for i in (53, 146):
        yield i, [inp, m, v, g, b, eps], bn
    yield 123, [inp, g, b, 2, eps], F.group_norm(inp, 2, g, b, eps)
    # This source reduces contiguous chunks, then normalizes NCHW
    # channels. With two batches that differs from torch.batch_norm.
    stats = inp.reshape(4, -1)
    yield (
        42,
        [inp, g, b],
        F.batch_norm(inp, stats.mean(1), stats.var(1, unbiased=False), g, b),
    )
    yield 58, [inp, 4, eps], inp / (inp.square().mean(1, keepdim=True) + eps).sqrt()
    g, b = rand(2, n)
    yield 30, [x, g, b, eps], F.layer_norm(x, (n,), g, b, eps)

    yield from convolution(n)


def convolution(n):
    side = 5 + (n % 3)
    line = rand(2, 2, n)
    image = rand(2, 2, side, side + 2)
    vol = rand(1, 2, side, side, side)
    for data, indices, pool in (
        (line, (77, 140, 143, 157), F.max_pool1d),
        (image, (102, 137, 138, 160), F.max_pool2d),
        (vol, (87,), F.max_pool3d),
    ):
        for i in indices:
            yield i, [data, 3, 2, 1, 1], pool(data, 3, 2, 1, 1)
    even = rand(2, 2, 2 * side, 2 * side + 2)
    yield 59, [even, 3, 2, 1, 1], F.max_pool2d(even, 3, 2, 1)
    yield 106, [vol, *([3] * 3), *([2] * 3), *([1] * 6)], F.max_pool3d(vol, 3, 2, 1)
    for data, indices, pool in (
        (line, (109,), F.avg_pool1d),
        (image, (56, 69, 108, 162), F.avg_pool2d),
        (vol, (151,), F.avg_pool3d),
    ):
        for i in indices:
            yield i, [data, 3, 1, 0], pool(data, 3, 1)
    bias = rand(3)
    c = rand(2)
    depth = rand(2, 1, 3, 3)
    point = rand(3, 2, 1, 1)
    cross = F.conv2d(image, depth, padding=1, groups=2)
    yield 3, [image, depth, point, bias, 3, 1, 1, 1], F.conv2d(cross, point, bias)
    for i in (22, 32):
        yield i, [image, point, bias], F.conv2d(image, point, bias)
    yield 64, [image, c], image + c[None, :, None, None]
    yield 126, [image, depth, c, 1, 1, 1, 1, 1, 1, True], cross + c[None, :, None, None]
    kernel = rand(3, 2, 3, 3)
    for i, last in ((96, True), (107, 1)):
        yield (
            i,
            [image, kernel, bias, 1, 1, 1, 1, 1, 1, last],
            F.conv2d(image, kernel, bias, padding=1),
        )
    trans = rand(2, 3, 3, 3)
    yield (
        28,
        [image, trans, bias, 1, 1, 1, side, side + 2, True],
        F.conv_transpose2d(image, trans, bias, padding=1),
    )
    yield 113, [image, trans, 1, 1, 1, 1], F.conv_transpose2d(image, trans, padding=1)
    k1 = rand(3, 2, 3)
    yield 99, [line, k1, bias, 1, 1, 1, 1], F.conv1d(line, k1, bias, padding=1)
    u = k1.transpose(0, 1).contiguous()
    yield 80, [line, u, 2, 1, 1, 0], F.conv_transpose1d(line, u, stride=2, padding=1)
    k3 = rand(3, 2, 3, 3, 3) * 0.25
    out = F.conv3d(vol, k3, bias, padding=1)
    yield 63, [vol, k3, bias, 1, 1, 1, 1], out
    yield 142, [vol, k3, bias, 3, 3, 3, *([1] * 10)], out
    trans = k3.transpose(0, 1).contiguous()
    out = F.conv_transpose3d(vol, trans, bias, padding=1)
    yield 43, [vol, trans, bias, 3, 1, 1, 1], out
    yield 105, [vol, trans, bias, side, side, side, 3, 3, 3, *([1] * 7), True], out
