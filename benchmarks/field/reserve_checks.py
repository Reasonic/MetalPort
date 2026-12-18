"""Independent CPU reference calculations for the second production panel."""

import torch
from torch.nn import functional as F

from benchmarks.field.oracles import I32, dims, flat, rand, rect, zero


def probes(large):
    h, w = large if isinstance(large, tuple) else ((7, 11) if large else (3, 5))
    yield from darknet(h, w)
    yield from kaldi(h, w)
    yield from transformer(h, w)
    yield from cntk(h, w)
    yield from caffe(h, w)


def darknet(h, w):
    n = h * w
    x, y = rand(2, h, w)
    z = zero(x)
    u = x.abs() + 0.125
    t = flat(n)
    for i, ref in (
        (2, z + 0.25),
        (26, x.clamp(-0.25, 0.25)),
        (114, torch.where(x.abs() < 0.25, z, x)),
    ):
        yield i, [n, 0.25, x, 1], {2: ref}, *t
    yield (
        7,
        [n, x, y, u, 0.5, 0.75, 0.125, 0.001, 3],
        {1: x + 0.125 * y / (1 - 0.5**3) / ((u / (1 - 0.75**3)).sqrt() + 0.001)},
        *t,
    )
    yield 12, [x, 1, h, w, zero(x[:, 0])], {4: x.mean(1)}, *flat(h)

    def sign(v):
        return torch.where(v > 0, 1.0, -1.0)

    label = (y > 0).float()
    yield 17, [n, x, y, z, z], {3: sign(y - x), 4: (x - y).abs()}, *t
    yield 21, [x, h, w, z], {3: sign(x) * x.abs().mean(1, keepdim=True)}, *flat(h)
    counts = F.avg_pool2d(torch.ones_like(x)[None], 3, 1, 1) * 9
    totals = F.avg_pool2d(x[None], 3, 1, 1) * 9
    yield 31, [x, n, w, h, 1, 3, 0.25, y], {7: y + 0.25 * (totals - counts * x)[0]}, *t
    yield 36, [n, 1.5, u, 1, z, 1], {4: u.pow(1.5)}, *t
    bias = rand(h)
    yield 41, [x, bias, 1, h, w], {0: x + bias[:, None]}, *t
    larger = rand(h * 2, w * 2)
    yield (
        46,
        [n, w, h, 1, 2, 1, 1, 2 * w, 2 * h, 1, larger, w, h, 1, 0.5, 0.25, x],
        {16: x * 0.5 + larger[::2, ::2] * 0.25},
        *t,
    )
    yield 51, [x, h, w, zero(x[0])], {3: x.sum(0)}, *flat(w)
    bias = rand(w)
    yield 56, [bias, x, h, w], {0: bias + x.sum(0)}, *flat(w)
    s, g = rand(2, h, w)
    yield 61, [n, x, y, s, z, z, z, g], {4: g * s, 5: g * (1 - s), 6: g * (x - y)}, *t
    norm = x.norm(dim=0)
    yield 71, [w, x, z, 1, h, w], {1: x / norm, 2: (1 - x / norm) / norm}, *flat(w)
    yield (
        76,
        [n, x, label, z, z],
        {3: sign(label), 4: torch.where(label.bool(), -x, x)},
        *t,
    )
    yield 86, [n, x, 1.0, label, 0.25], {1: x.masked_fill(label.bool(), 0.25)}, *t
    p = x.sigmoid()
    yield 96, [n, p, label, z, z], {3: label - p, 4: -label * p.log()}, *t
    m, v, md, vd = rand(4, h, 1)
    v = v.abs() + 0.5
    yield (
        102,
        [n, x, m, v, md, vd, 1, h, w, y],
        {9: y / (v + 0.00001).sqrt() + (2 * vd * (x - m) + md) / w},
        *t,
    )
    for i in (106, 111):
        ref = y.flatten().clone()
        ref[1::2] = x.flatten()[: n // 2 * 2 : 2] * (0.25 if i == 111 else 1.0) + (
            ref[1::2] if i == 111 else 0
        )
        yield (
            i,
            [n // 2, *([0.25] if i == 111 else []), x, 0, 2, y, 1, 2],
            {5 if i == 111 else 4: ref.view_as(y)},
            *t,
        )
    yield 121, [x, n, z], {2: sign(x)}, *t
    col = F.unfold(x[None, None], 3, padding=1)
    yield 91, [n, x, h, w, 3, 1, 1, h, w, zero(col)], {9: col}, *t
    yield (
        81,
        [n, col, h, w, 3, 1, 1, h, w, z],
        {9: F.fold(col, (h, w), 3, padding=1)[0, 0]},
        *t,
    )
    yield 127, [n, x, h, w, 3, 3, 1, 1, 1, 1, 1, 1, h, w, zero(col)], {14: col}, *t


def caffe(h, w):
    n = h * w
    x, y = rand(2, h, w)
    z = zero(x)
    u = x.abs() + 0.125
    t = flat(n)
    row = rand(h, 1)
    col = rand(1, w).abs() + 0.5
    bias = rand(h, 1)
    mask = torch.randint(3, x.shape, dtype=I32)
    label = (row > 0).float()
    yield (
        0,
        [2 * n, x, w, 2, h, zero(x.repeat_interleave(2, 0))],
        {5: x.repeat_interleave(2, 0)},
        *flat(2 * n),
    )
    yield (
        5,
        [n, w, 1.0, False, 0.5, label, x, row.square(), z],
        {
            8: torch.where(
                label.bool(),
                0.5 * x,
                -0.5 * (1 - row.abs()).relu() / (row.abs() + 1e-4) * x,
            )
        },
        *t,
    )
    for i, r in [
        (10, F.softplus(x)),
        (25, x.sigmoid()),
        (85, x.abs()),
        (105, x.exp()),
        (135, x.exp()),
    ]:
        yield i, [n, x, z], {2: r}, *t
    yield 15, [n, x, mask, 1, 2.0, z], {5: x * 2 * (mask > 1)}, *t
    yield 20, [n, x, bias, h, w, z], {5: x + bias}, *t
    yield 30, [n, y, x, z, 0.125], {3: torch.where(x > 0, y, 0.125 * y)}, *t
    yield 35, [n, x, 2, mask, z], {4: x * (mask == 2)}, *t
    yield 40, [n, 1, h, w, col, x], {5: x / col}, *t
    sig = x.sigmoid()
    yield 45, [n, y, sig, z], {3: y * sig * (1 - sig)}, *t
    yield 50, [n, x, row, bias, h, w, z], {6: x * row + bias}, *t
    yield 55, [1, h, w, x, zero(col)], {4: x.sum(0, keepdim=True)}, *flat(w)
    yield 60, [n, 0.25, x], {2: z + 0.25}, *t
    elu = F.elu(x, alpha=0.5)
    yield 65, [n, y, elu, x, z, 0.5], {4: torch.where(x > 0, y, y * (elu + 0.5))}, *t
    yield 70, [n, u, z], {2: u.log()}, *t
    yield 75, [n, 1, h, w, col, x], {5: x - col}, *t
    classes = torch.randint(w, (h,))
    onehot = F.one_hot(classes, w).float()
    true = (x * onehot).sum(1)
    acc = ((x >= true[:, None]).sum(1) <= 2).float()
    cols = classes.float()
    yield (
        80,
        [
            h,
            x,
            cols,
            zero(onehot.T.contiguous()),
            zero(onehot.T.contiguous()),
            h,
            w,
            1,
            w,
            2,
            False,
            -1,
        ],
        {3: onehot.T.contiguous() * acc, 4: onehot.T.contiguous()},
        *flat(h),
    )
    yield (
        100,
        [h, x, cols, zero(cols), h, w, 1, w, 2, False, -1, zero(cols)],
        {3: acc, 11: torch.ones(h)},
        *flat(h),
    )
    yield 90, [n, x, z, -0.25, 0.75], {2: x.clamp(-0.25, 0.75)}, *t
    truth = mask.float() - 1
    yield 95, [n, -1, truth, x], {3: x * (truth != -1)}, *t
    yield 109, [n, x, z, 0.125], {2: F.leaky_relu(x, 0.125)}, *t
    yield 113, [n, 0.5, x], {2: x + 0.5}, *t
    yield 117, [n, h, w, x, z, row, 1], {4: torch.where(x > 0, x, x * row)}, *t
    yield 120, [n, x, y, z], {3: x - y}, *t
    yield 125, [n, x, u, -0.5, z], {4: x / u.sqrt()}, *t
    yield 129, [n, x, row, h, w, z], {5: x * row}, *t
    whole = rand(h, w + 2)
    result = whole.clone()
    result[:, 1:-1] = x
    yield (
        131,
        [n, whole, True, h, 1, w + 2, w, 1, z],
        {8: whole[:, 1:-1].contiguous()},
        *t,
    )
    pair = torch.stack([x, y])
    yield 133, [n, pair, w, 2, h, z], {5: x + y}, *t
    g2 = y.abs() + 0.1
    hi = 0.75 * u + 0.25 * x.square()
    gi = x * ((g2 + 0.01) / (hi + 0.01)).sqrt()
    yield (
        137,
        [n, x, u, g2, 0.75, 0.01, 0.125],
        {1: 0.125 * gi, 2: hi, 3: 0.75 * g2 + 0.25 * gi.square()},
        *t,
    )
    yield 141, [n, x, True, h, 1, w + 2, w, 1, whole], {8: result}, *t
    m = 0.75 * y + 0.25 * x
    v = 0.5 * u + 0.5 * x.square()
    yield (
        143,
        [n, x, y, u, 0.75, 0.5, 0.01, 0.125],
        {1: 0.125 * m / (v.sqrt() + 0.01), 2: m, 3: v},
        *t,
    )
    good = (truth != -1).float()
    yield (
        147,
        [n, x, truth, z, True, -1, z],
        {
            3: -F.binary_cross_entropy_with_logits(x, truth, reduction="none") * good,
            6: good,
        },
        *t,
    )
    yield (
        151,
        [h, x, cols, y, h, w, 1, True, 0, zero(cols)],
        {3: (y - onehot) * (cols != 0)[:, None], 9: (cols != 0).float()},
        *flat(h),
    )
    yield 153, [n, h, w, y, x, z, row, 1], {5: torch.where(x > 0, y, y * row)}, *t
    yield 155, [n, 0.25, x, z], {3: (x > 0.25).float()}, *t
    yield 157, [n, y, x, z, -0.25, 0.75], {3: y * ((x >= -0.25) & (x <= 0.75))}, *t
    yield 165, [1, h, w, x, y, zero(col)], {5: (x * y).sum(0, keepdim=True)}, *flat(w)
    index = torch.randperm(2 * h)
    packed = rand(2 * h, w)
    yield (
        167,
        [
            n,
            w,
            packed,
            index.float(),
            torch.arange(h).float() * 2,
            torch.full((h,), 2.0),
            z,
        ],
        {6: packed[index].reshape(h, 2, w).sum(1)},
        *t,
    )
    acts = rand(h, 4, w)
    acts[:, :3] = acts[:, :3].sigmoid()
    acts[:, 3] = acts[:, 3].tanh()
    diff = rand(h, 4, w)
    ref = diff * acts * (1 - acts)
    ref[:, 3] = diff[:, 3] * (1 - acts[:, 3].square())
    yield 123, [4 * n, w, acts, diff, zero(acts)], {4: ref}, *flat(4 * n)
    i, f, o, g = acts.unbind(1)
    c = label * f * x + i * g
    hidden = o * c.tanh()
    yield 139, [n, w, x, acts, label, z, z], {5: c, 6: hidden}, *t
    dh = rand(h, w)
    dc = y + dh * o * (1 - c.tanh().square())
    yield (
        169,
        [n, w, x, acts, c, hidden, label, y, dh, z, zero(acts)],
        {
            9: dc * f * label,
            10: torch.stack([dc * g, dc * label * x, dh * c.tanh(), dc * i], 1),
        },
        *t,
    )
    pool = [1, 1, h, w, h - 1, w - 1, 2, 2, 1, 1]
    patches = F.unfold(u[None, None], 2)
    pooled = patches.square().sum(1) / patches.sum(1)
    yield (
        159,
        [pooled.numel(), u, *pool, zero(pooled)],
        {12: pooled},
        *flat(pooled.numel()),
    )
    _, idx = F.max_pool2d(u[None, None], 2, 1, return_indices=True)
    grad = rand(h - 1, w - 1)
    expected = z.flatten().scatter_add(0, idx.flatten(), grad.flatten()).view_as(z)
    yield 161, [n, grad, idx.int(), None, *pool, 0, 0, z], {16: expected}, *t
    yield 163, [n, idx.float(), grad, *pool, z], {13: expected}, *t
    avg = F.fold(grad.view(1, 1, -1).repeat(1, 4, 1) * 0.25, (h, w), 2)
    yield 149, [n, grad, *pool, 0, 0, z], {14: avg[0, 0]}, *t


def cntk(h, w):
    x = rand(h, w)
    n = x.numel()
    t = flat(n)
    z = zero(x)
    val = rand(1)
    yield 3, [z, val, n], {0: z + val}, *t
    yield 8, [0.75, x, n], {1: 0.75 * x}, *t
    yield 13, [zero(x[:, 1]), x, w, h, 1], {0: x[:, 1]}, *flat(h)
    yield 18, [z, x, n], {0: x.sign()}, *t
    big = rand(h, 513 if w > 8 else w)
    yield (
        23,
        [big, zero(big), h, big.size(1)],
        {1: F.one_hot(big.argmax(1), big.size(1)).float()},
        (h,),
        (512,),
    )
    mask = torch.randint(2, (h,), dtype=torch.int8)
    yield (
        28,
        [x, mask, h, w, 0.5, 1],
        {0: torch.where(mask[:, None] > 0, x, 0.5)},
        (h,),
        (32,),
    )
    yield 32, [x, n, 0.25, 0.5], {0: (x > 0.25).float() * 0.5}, *t
    target = torch.tensor([1.0, 0.0])
    yield 38, [torch.arange(n).float(), n, target], {2: torch.ones(2)}, *t
    a = torch.arange(h, dtype=I32)
    b = torch.randint(w, (h,), dtype=I32)
    v = rand(h)
    csr = [v, torch.arange(h + 1, dtype=I32), b]
    sp = zero(x.T.contiguous())
    sp[b.long(), a.long()] = v
    dense = rand(w, h)
    yield 43, [0.5, *csr, dense, h], {4: dense + 0.5 * sp}, *flat(h)
    yield 103, [*csr, dense, zero(dense), h], {4: dense * sp}, *flat(h)
    expected = torch.cat([x, x.roll(-1, 0), x.roll(-2, 0)], 1)
    yield 48, [zero(expected), x, 3 * n, w, h, 3 * w, 1, 1], {0: expected}, *flat(3 * n)
    dest = rand(2 * h, w)
    ref = dest.clone()
    ref[::2] = x
    yield 53, [dest, x, n, w, 2, 1], {0: ref}, *t
    first, second = x[:, :2].contiguous(), x[:, 2:].contiguous()
    yield 63, [z, (first, second), torch.tensor([0, 2, w]), 2, n, w, h], {0: x}, *t
    # One tile per output avoids overwriting a live shared reduction.
    lhs = rand(512, h) * 0.25
    rhs = rand(w, 512) * 0.25
    picks = torch.randint(w, (h, 2), dtype=I32)
    ref = (lhs.T[:, None] * rhs[picks.long()]).sum(2)
    yield (
        68,
        [zero(ref), picks, h, 2, lhs, 512, rhs, zero(ref)],
        {7: ref},
        (2 * h,),
        (512,),
    )
    yield (
        73,
        [zero(second), x, second.numel(), 2, w - 2, w],
        {0: second},
        *flat(second.numel()),
    )
    sq = rand(h, h)
    yield 78, [zero(v), sq, h * h, h], {0: sq.diag()}, *flat(h * h)
    ref = sq.clone()
    ref.diagonal().copy_(v)
    yield 83, [sq, v, h, h], {0: ref}, *flat(h)
    yield 88, [x, n], {0: torch.where(x < 0, x.exp(), (-x).exp() - 1)}, *t
    patches = F.unfold(x[None, None], 3, padding=1).transpose(1, 2).contiguous()
    yield (
        93,
        [zero(patches), x, 1, h, w, 1, h, w, 1, 3, 3, 1, 1, True],
        {0: patches},
        *t,
    )
    idx = torch.randperm(h)
    yield 98, [idx.float(), x, z, w, h, n], {2: x[idx]}, *t


def transformer(h, w):
    def ar(k):
        return torch.arange(k, dtype=I32)

    x = rand(h, w)
    seq = ar(h) + 1
    done = seq % 2 == 0
    for i, step in ((1, 1), (92, -1)):
        yield i, [seq, done, h], {0: seq + (~done).int() * step}, *flat(h)
    idx = torch.randperm(h, dtype=I32)
    q = idx.long()
    data = rand(h, w, 3)
    mask = rand(h, w, w)
    yield (
        6,
        [zero(data), zero(mask), zero(seq), data, mask, seq, idx, h, w, 3],
        {0: data[q], 1: mask[q], 2: seq[q]},
        *flat(mask.numel()),
    )
    tokens = torch.stack([seq + 1, seq])
    words = torch.stack(
        [seq + 1, seq + done.int(), ar(h) * 0 + 2, ar(h) * 0 - 1], 1
    ).contiguous()
    yield (
        11,
        [tokens, zero(tokens), words, zero(done), 0, 2, h, 1, 1],
        {3: ~done},
        (1, h),
        (32,),
    )
    yield 16, [zero(seq), h], {0: ar(h)}, (1,), (32,)
    offsets = ar(h + 1)
    yield (
        27,
        [zero(offsets), seq, h],
        {0: F.pad(seq.cumsum(0, dtype=I32), (1, 0))},
        (1,),
        (32,),
        4 * (h + 1),
    )
    bias = rand(w)
    yield (
        37,
        [torch.zeros(h, w + 2), torch.zeros(w + 2), x, bias, h, w, w + 2],
        {0: F.pad(x, (0, 2)), 1: F.pad(bias, (0, 2))},
        *flat(h * (w + 2)),
    )
    yield (
        72,
        [torch.zeros(h + 2, w), x, w, h, h + 2],
        {0: F.pad(x, (0, 0, 0, 2))},
        *flat((h + 2) * w),
    )
    lookup = rand(h, 16)
    d = ar(w)[None, :] - ar(w)[:, None]
    buckets = (
        torch.where(
            d.abs() < 4,
            d.abs(),
            4 + (d.abs() / 4).clamp(min=1).log2().int().clamp(max=3),
        )
        + (d > 0).int() * 8
    )
    yield (
        42,
        [zero(mask), lookup, h, w, 16, True, 64],
        {0: lookup[:, buckets.long()]},
        (h,),
        (32,),
    )
    yield (
        62,
        [torch.zeros(w, h, 3), data, h, w, 3],
        {0: data.transpose(0, 1)},
        *flat(data.numel()),
    )
    init = torch.rand(h)
    prob = torch.rand(h)
    decay = torch.rand(h)
    floor = torch.rand(h)
    yield (
        67,
        [prob, init, seq, decay, floor, seq + done.int(), h],
        {0: torch.where(done, torch.maximum(prob * decay, floor), init)},
        (1,),
        (h,),
    )
    yield 77, [torch.zeros(h, 3), data, h, w, 3], {0: data.sum(1)}, (h,), (32,)
    mat = rand(h + 32, w + 32)
    yield (
        82,
        [torch.zeros(w + 32, h + 32), mat, h + 32, w + 32],
        {0: mat.T},
        ((w + 63) // 32, (h + 63) // 32),
        (32, 32),
    )
    full = rand(2 * h, w)
    yield 101, [zero(x), full, ar(h), w], {0: full[::2]}, (h,), (32,)
    replaced = full.clone()
    replaced[::2] = x
    yield 107, [x, full, ar(h), w], {1: replaced}, (h,), (32,)
    yield (
        110,
        [torch.zeros(h, w, dtype=I32), zero(offsets), zero(offsets), h, w],
        {0: ar(w).repeat(h, 1), 1: offsets * w, 2: offsets * w},
        *flat(h * w),
    )
    yield 115, [zero(x), x, idx, h, w], {0: x[q]}, *flat(h * w)
    # Four-word vector copies have an integer storage ABI.
    vec = torch.randint(1 << 20, (2, h, w, 8, 4), dtype=I32)
    for i, ref in (
        (22, F.pad(vec.transpose(2, 3), (0, 0, 0, 2))),
        (57, F.pad(vec, (0, 0, 0, 0, 0, 2))),
    ):
        yield (
            i,
            [zero(ref), vec, h, 32, w, w + 2],
            {0: ref},
            (((w + 2) * 8 + 31) // 32, 2, h),
            (32,),
        )

    def signed(*args):
        return torch.randint(-128, 128, args, dtype=torch.int8)

    raw = signed(2, h, 2, w, 32)
    out = raw.permute(0, 3, 1, 2, 4).contiguous()
    yield (
        47,
        [zero(out), raw, 2, w, h, 64, None, None, h * 64, w * 64],
        {0: out},
        (w, 2),
        (16, h),
    )
    packed = signed(2, h, 32)
    bias = rand(2, 1, 32)
    res = rand(2, h, 32)
    yield (
        52,
        [zero(res), packed, res, bias, h, 64, torch.tensor([0.125])],
        {0: res + packed.float() * 0.125 + bias},
        (h,),
        (16,),
    )
    weight = torch.rand(2, 1, 32)
    yield (
        87,
        [zero(res), packed.int(), res, bias, h, 64, weight, torch.tensor([0.5]), 1],
        {0: res + packed.float() * (0.5 / 127) * weight / 127 + bias},
        (h,),
        (16,),
    )
    for i in (33, 97):
        side = 4 if w < 8 else 6
        args = (2, side // 2, side // 2, 2, 2, 32)
        a = rand(*args) if i == 33 else signed(*args)
        b = a.transpose(2, 3).reshape(2, side, side, 32).roll((1, 1), (1, 2))
        grid, block = (
            ((side, side, 2), (32,))
            if i == 33
            else ((1, (side * side + 31) // 32, 2), (8, 32))
        )
        yield (
            i,
            [zero(b), a, 2, side * side // 4, 4, 2, side, side, 1, 32],
            {0: b},
            grid,
            block,
        )


def kaldi(h, w):
    def ar(k):
        return torch.arange(k, dtype=I32)

    x, y, u = rand(3, h, w)
    z = zero(x)
    d = dims(h, w, w)
    n = h * w
    t = rect(h, w)
    flatmat = flat(n)
    rows = torch.randperm(h, dtype=I32)
    cols = torch.randperm(w, dtype=I32)
    selected = torch.randint(w, (h,), dtype=I32)
    r, c = rows.long(), cols.long()
    yield 4, [z, x, cols, d, w], {0: x[:, c]}, *t
    yield (
        9,
        [torch.zeros(h), h, x, w, False, selected],
        {0: x[ar(h), selected]},
        *flat(h),
    )
    yield 14, [0.25, y, x, rows, d, w], {1: y + 0.25 * x[r]}, *t
    yield 104, [0.25, y, x, rows, d, w], {1: y + 0.25 * x[r.argsort()]}, *t
    yield 112, [z, x, rows, d, w], {0: x[r]}, *t
    v = rand(h, 1).abs() + 0.25
    s = rand(1, w)
    yield (
        29,
        [z, x, x.amax(1), d, w, 1, w],
        {0: (x == x.amax(1, keepdim=True)).float()},
        *t,
    )
    yield 34, [x, v, d], {0: x / v}, *t
    yield 44, [x, y, d, w], {0: x * y}, *t
    yield 74, [x, -0.25, d], {0: z - 0.25}, *t
    yield 89, [z, x, 0.25, d, w], {0: x.clamp(min=0.25)}, *t
    yield 99, [x, 0.25, z, n], {0: x.clamp(min=0.25), 2: (x < 0.25).float()}, *flatmat
    yield 108, [0.5, x, y, u, 0.25, n], {1: 0.5 * y * u + 0.25 * x}, *flatmat
    yield 116, [x, s, d], {0: x * s}, *t
    yield 122, [z, d, s], {0: s.expand_as(x)}, *t
    yield 124, [x, y, u, d, w, w, 0.5, 0.25], {0: 0.5 * y * u + 0.25 * x}, *t
    yield 128, [0.25, x.T.contiguous(), y, d, h], {2: y + 0.25 * x}, *t
    yield 130, [0.5, s, dims(1, w, w), x, d], {3: x + 0.5 * s}, *t
    yield 134, [x, n], {0: x.exp()}, *flatmat
    yield (
        136,
        [-1, h + 1, w, x, w, 0, h - 1, torch.zeros(h + 2, w), w],
        {7: x[torch.arange(-1, h + 1).clamp(0, h - 1)]},
        *t,
    )
    more = rand(2 * h, 2 * w)
    total = more.view(2, h, 2, w).sum((0, 2))
    yield 119, [0.25, more.T.contiguous(), 2, 2, x, d, 2 * h], {4: x + 0.25 * total}, *t
    pairs = torch.stack([ar(h), ar(h) + 2], 1)
    yield (
        126,
        [x, d, more, dims(2 * h, 2 * w, 2 * w), pairs],
        {0: x + more[:h, :w] + more[1 : h + 1, :w]},
        *t,
    )
    sq = rand(h, h)
    dim = dims(h, h, h)
    region = rect(h, h)
    a, b = torch.tril_indices(h, h)
    tri = sq[a, b]
    diag = a == b
    for i, op in [(39, zero(tri) + 0.5), (94, tri + 0.5), (138, tri * 0.5)]:
        yield i, [tri, 0.5, h], {0: torch.where(diag, op, tri)}, *flat(h)
    vec = rand(h)
    expected = vec.clone()
    expected[0] += 0.5 * 1.25
    yield (
        24,
        [h, 3.0, 0.5, torch.tensor([2.0]), 4, tri, vec],
        {5: tri + diag * 1.25, 6: expected},
        *flat(h),
    )
    yield 59, [sq, dim], {0: sq.tril() + sq.tril(-1).T}, *region
    yield 64, [sq, dim], {0: sq.tril()}, *region
    yield 69, [sq, zero(tri), dim], {1: tri}, *region
    yield 140, [sq, zero(tri), dim], {1: 0.5 * (tri + sq[b, a])}, *region
    # One stored element per sparse row, including the transpose paths.
    vals = rand(h)
    csr = [ar(h + 1), rows, vals]
    rr = ar(h).long()
    sm = zero(sq)
    sm[rr, r] = vals
    warp = (((h + 3) // 4,), (32, 4))
    yield 49, [sq, dim, *csr, zero(vals)], {5: sq[r, rr] * vals}, *warp
    yield 79, [sq, dim, *csr, zero(vals)], {5: sq[rr, r] * vals}, *warp
    yield 54, [zero(sq), dim, *csr], {0: sm}, *warp
    yield 84, [zero(sq), dim, *csr], {0: sm.T}, *warp

    yield 142, [x, y, d, w], {0: torch.minimum(x, y)}, *t
    yield 144, [z, d, v], {0: v.expand_as(x)}, *t
    yield 146, [0.25, x, d, y, w, 1, s, 0.5], {1: 0.25 * y * s + 0.5 * x}, *t
    yield 148, [0.25, s, 0.5, x, d], {3: 0.25 * s + 0.5 * x}, *t
    yield 150, [zero(sq), tri, dim], {0: sq.tril().T}, *region
    yield 152, [zero(sq), tri, dim], {0: sq.tril()}, *region
    yield (
        154,
        [x.sign(), n, -1.0, 0.25],
        {0: x.sign().masked_fill(x < 0, 0.25)},
        *flatmat,
    )
    yield 156, [z, x, -1.0, 1.0, d, w], {0: x.clamp(-1, 1).exp()}, *t
    yield 158, [x, v, d], {0: x * v}, *t
    yield 162, [x, v, d, 1, w], {0: x * v}, *t
    pos = x.abs() + 0.25
    yield 166, [z, pos, d, w], {0: pos.log()}, *t
    yield 168, [z, y, x, d, w, w], {0: y * (1 - x.square())}, *t
    yield 170, [torch.zeros(h), 1, x, d, h], {0: x[:, 1]}, *flat(h)
    yield 171, [z, y, x, d, w, w], {0: x * (1 - x) * y}, *t
    yield 172, [z, x, d, w], {0: x.exp()}, *t
    yield (
        173,
        [torch.zeros(h, dtype=torch.int64), 1, x, d, h],
        {0: x[:, 1].double().view(torch.int64)},
        *flat(h),
    )
    yield 174, [x, n], {0: z + 1}, *flatmat
    yield 175, [z, x, rows, d, d], {0: x[r]}, *t
    ranges = torch.stack([ar(w), ar(w) + 2], 1)
    yield (
        176,
        [z, d, more, dims(2 * h, 2 * w, 2 * w), ranges],
        {0: more[:h, :w] + more[:h, 1 : w + 1]},
        *t,
    )
    yield 177, [z, n, 0.125], {0: ar(n).reshape(h, w) + 0.125}, *flatmat
    yield 178, [sq, dim], {0: sq.triu() + sq.triu(1).T}, *region
    yield 179, [z, y, x, d, w, w, s, -s], {0: torch.where(x > 0, s, -s) * y}, *t
    yield 180, [z, x, d, w], {0: torch.where(x < 0, x.exp(), 1 + x)}, *t
    splice = x[(ar(h)[:, None] + ar(3) - 1).clamp(0, h - 1)]
    yield 181, [h, w, -1, 3, x, w, zero(splice), 3 * w], {6: splice}, (h,), (32,)
    indices = torch.stack([ar(h), selected], 1)
    ref = x.clone()
    ref[rr, selected] += 0.5 * vals
    yield 182, [d, 0.5, indices, vals, h, x], {5: ref}, *flat(h)
    yield 183, [sq, dim, 0.5, *csr], {0: sq + 0.5 * sm.T}, *warp
    lower = sq.tril()
    mat = rand(h, h)
    product = 0.5 * lower.T @ lower
    sy = product + 0.25 * mat
    # The two original stores both execute on diagonal elements.
    sy.diagonal().copy_(product.diag() + 0.25 * sy.diag())
    yield 184, [0.5, 0.25, lower, dim, mat, dim], {4: sy}, *region
    shrunk = x - x.sign() * 0.125
    flip = (((shrunk - 0.25 * y) > 0) ^ (x > 0)) & (x != 0)
    yield (
        185,
        [x, y, 0.125, 0.25, d, w],
        {0: shrunk.masked_fill(flip, 0), 1: y.masked_fill(flip, 0)},
        *t,
    )
    yield 186, [z, x, 0.25, d, w], {0: x.clamp(max=0.25)}, *t
    yield 187, [tri, zero(sq), dim], {1: lower + lower.tril(-1).T}, *region
    yield 188, [0.5, x, y, d, w], {2: 0.5 * x + y}, *t
    ratio = torch.rand_like(x)
    yield (
        189,
        [x, ratio, 0.5, 2.0, 1.0, dims(0), n],
        {0: x * (ratio / 0.5).clamp(0.5, 2.0)},
        *flatmat,
    )
    mask = torch.randint(2, x.shape, dtype=torch.int8)
    yield 190, [x, mask, d, d], {0: x * mask}, *t
    yield 191, [zero(vec), tri, h], {0: sq.diag()}, *flat(h)
    yield 192, [pos, torch.zeros(1), n], {0: pos.log()}, *flatmat
    ref = x.clone()
    ref[rr, selected] += 0.5
    yield 193, [0.5, x, d, selected], {1: ref}, *flat(h)
    yield 194, [pos, d], {0: pos.reciprocal()}, *t
    divisor = pos * mask
    yield (
        195,
        [x, y, divisor, z, d, w, w, w],
        {3: torch.where(divisor == 0, x, x * y / divisor)},
        *t,
    )
    yield 196, [0.25, more, 2, 2, x, d, 2 * w], {4: x + 0.25 * total}, *t
    yield 197, [z, x, d, w], {0: x.tanh()}, *t
    yield 198, [sq, dim, 0.5, *csr], {0: sq + 0.5 * sm}, *warp
    yield 199, [x, 0.25, z, n], {0: x.clamp(max=0.25), 2: (x > 0.25).float()}, *flatmat
