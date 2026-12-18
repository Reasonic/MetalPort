"""Small numerical oracles for the pinned production kernel bodies.

Gold values are computed before any buffer moves onto Metal. All untouched
inputs and padding are checked by numerical.execute as well.
"""

import numpy as np
import torch
from torch.nn import functional as F

I32 = torch.int32
L = torch.int64
B = torch.uint8
rand = torch.randn
zero = torch.zeros_like


def dims(*args):
    return torch.tensor(args, dtype=I32)


def flat(n):
    return ((n + 63) // 64,), (64,)


def rect(h, w):
    return ((w + 7) // 8, (h + 3) // 4), (8, 4)


def byte(*args):
    return torch.randint(256, args, dtype=B)


def operators(large):
    h, w = large if type(large) is tuple else ((5, 9) if large else (3, 4))
    large = (h + w) % 2 == 0 if type(large) is tuple else large
    n = h * w
    x, y = rand(2, h, w)
    d = flat(n)
    hw = rect(h, w)
    shape = dims(h, w, w)
    a = rand(h, 3, w)
    yield 0, [a, zero(x), n, w, 3], {1: a.sum(1)}, *d
    yield 1, [n, x, zero(x), 0.25], {2: F.elu(x, 0.25)}, *d
    ids = torch.randint(0, 97, (n,), dtype=I32)
    norm = torch.stack((ids * 0 + 7, ids * 0 + 19, ids), 1).long()
    yield 2, [n, ids, zero(norm), 7, 19], {2: norm}, *d
    ref = x.clone()
    ref.flatten()[::2] += 0.75
    yield 3, [(n + 1) // 2, 0.75, x, 2], {2: ref}, *d
    square = rand(w, w)
    j, i = torch.tril_indices(w, w)
    upper = square[i, j]
    yield 5, [square, zero(upper), dims(w, w, w)], {1: upper}, *rect(w, w)
    tile = x.repeat(2, 3)
    yield 7, [zero(tile), x, tile.numel(), w, h, 3 * w], {0: tile}, *flat(tile.numel())
    diag = square.diagonal()
    yield 8, [zero(diag), square, 0, w, w + 1, 1], {0: diag}, *flat(w)
    bias = rand(w)
    yield 9, [x, bias, w, 1, n], {0: x + bias}, *d
    yield 11, [x, bias, w], {0: x + bias}, (h,), (w,)
    weight = rand(h)
    im = rand(h, 4, 6)
    dy = rand(h, 2, 3)
    grad = im + torch.repeat_interleave(
        (dy * weight[:, None, None]).repeat_interleave(2, 1), 2, 2
    )
    yield 12, [im, dy, weight, h, 4, 6, 2, 2, 2, 2], {0: grad}, (h, 1), (4, 2)
    pixels = byte(2, h + 1, w + 2, 3)
    crop = pixels[:, 1:, 1 : 1 + w].contiguous()
    yield (
        13,
        [pixels, zero(crop), 3, w + 2, h + 1, w, h, w, h, 1, 1],
        {1: crop},
        ((3 * n + 31) // 32, 2),
        (32,),
    )
    sizes = torch.randint(1, 25, (2, h), dtype=I32)
    q, k = F.pad(sizes.cumsum(1, dtype=I32), (1, 0))
    lens = F.pad(sizes, (0, 3))
    yield (
        14,
        [h, h + 3, q, k, zero(lens[0]), zero(lens[1])],
        {4: lens[0], 5: lens[1]},
        *flat(h + 3),
    )
    scale = y.abs() + 0.1
    scale[0, 0] = 0
    yield 15, [scale, w, h, w, x], {4: x / torch.where(scale == 0, 1.0, scale)}, *hw
    pos = torch.rand(h, 4, 6) + 0.1
    choices = pos.reshape(h, 2, 2, 3, 2).transpose(2, 3).reshape(h, 2, 3, 4)
    r = torch.rand(h, 2, 3)
    pick = (choices.cumsum(-1) < r[..., None] * choices.sum(-1, keepdim=True)).sum(-1)
    selected = choices.gather(-1, pick[..., None]).squeeze(-1)
    offsets = (
        torch.arange(h * 24).reshape(h, 2, 2, 3, 2).transpose(2, 3).reshape(h, 2, 3, 4)
    )
    indices = offsets.gather(-1, pick[..., None]).squeeze(-1).float()
    yield (
        16,
        [r.numel(), pos, 1, h, 4, 6, 2, 3, 2, 2, 2, 2, r, zero(r)],
        {12: indices, 13: selected},
        *flat(r.numel()),
    )
    yield 17, [x, y, zero(x), 1.75, n], {2: x * 1.75 + y}, *d
    yield 18, [zero(x), 0.5, n], {0: torch.full_like(x, 0.5)}, *d
    yield 19, [zero(x), x, shape, w], {0: (x > 0).float()}, *hw
    pos = rand(h)
    yield 20, [x, bias, pos, h, w, h], {0: x + bias + pos.repeat(w).reshape_as(x)}, *d
    dest = rand(h, w)
    yield 21, [n, x, y, dest], {3: dest + x * y}, *d
    cols = torch.arange(w, dtype=I32) * 2
    pool = rand(h, w, 2)
    yield (
        22,
        [h, cols, zero(cols), dims(2, 0, 1), pool, 2 * w, zero(x), w],
        {6: pool.amax(-1)},
        (1, h),
        (16,),
    )
    ir = torch.randint(20, (h,), dtype=I32)
    ic = torch.randint(30, (w,), dtype=I32)
    offset = 4 - ir[:, None] - ic
    yield 23, [ir, ic, zero(offset), 4, w], {2: offset}, (h,), (8,)
    yield 24, [3, w, zero(ic)], {2: torch.arange(w, dtype=I32) * 3}, (1,), (4,)
    batch = rand(2, h, w)
    gather = batch[:, [-1, 1, 0]]
    gather[:, 2] = 0
    yield (
        25,
        [gather.numel(), w, h, 3, batch, dims(-1, 1, h), zero(gather)],
        {6: gather},
        *flat(gather.numel()),
    )
    state = torch.tensor([123, 2**35 + 3])
    yield 28, [zero(state), state[:1].clone(), 2**35 + 3], {0: state}, *d
    code = torch.randint(100, (h, w, 4), dtype=I32)
    better = y < x
    yield (
        29,
        [zero(code), x, code, y, n, 4],
        {0: code * better[..., None], 1: torch.minimum(x, y)},
        *d,
    )
    order = torch.randperm(h)
    update = x.clone()
    update[order] = x[order] * 0.95 - 0.125 * y
    yield (
        30,
        [x, y, order, torch.tensor([h]), w, w, w, 0, 0.125, 0.05, 0, 0],
        {0: update},
        *hw,
    )
    yield 31, [0.75, w, h, x], {3: torch.full_like(x, 0.75)}, *hw
    yield 32, [n, x, y, zero(x)], {3: x * y}, *d
    keys = torch.randint(2**40, (n + 1,))
    keys[1] = keys[0]
    leading = dims(*(64 - int(v).bit_length() for v in (keys[:-1] ^ keys[1:]).tolist()))
    yield 33, [keys, zero(leading), n], {1: leading}, *d
    vec = rand(h)
    yield (
        34,
        [0.5, x, shape, vec, y, w, 1, 0.25],
        {1: 0.5 * vec[:, None] * y + 0.25 * x},
        *hw,
    )
    img = rand(2, 3, h, w)
    pooled = img.mean((2, 3))
    yield 35, [6, w, h, 3, img, zero(pooled)], {5: pooled}, *flat(6)
    transposed = img.permute(2, 0, 1, 3).contiguous()
    yield (
        36,
        [zero(transposed), img, 2, 3, h, w, 2, 0],
        {0: transposed},
        *flat(img.numel()),
    )
    for i, func in [(37, torch.min), (76, torch.max)]:
        values, indices = func(x, 1)
        yield (
            i,
            [x, zero(values), zero(values), w, h, True],
            {1: indices.float(), 2: values},
            *flat(h),
        )
    yield 38, [n, x, zero(x)], {2: x.square()}, *d
    for i in (39, 68, 93):
        v = F.interpolate(
            img,
            scale_factor=2.0,
            mode="nearest" if i == 93 else "bilinear",
            antialias=i == 39,
        )
        stride = [4 * s for s in reversed(img.stride())]
        args = (
            [img, zero(v), *stride]
            + ([] if i == 93 else [w, h])
            + [w * 2, h * 2, 3, 2, 2.0, 2.0, 1.0, 1.0]
        )
        if i != 93:
            args.append(0.5)
        yield i, args, {1: v}, *flat(v.numel())
    divisor = x.clone()
    divisor[0] = 0
    yield 40, [divisor, n, dims(0)], {2: dims(1)}, *d
    bgra = byte(h, w, 4)
    b, g, r = bgra[..., :3].float().unbind(-1)
    gray = (
        ((b * 0.114).double() + g.double() * 0.587 + r.double() * 0.299).float().byte()
    )
    yield 41, [bgra, zero(gray), h, w, n, 4], {1: gray}, *hw
    yield 42, [ids, ids.long(), n, 2**31 + 3], {1: ids.long() * (2**31 + 3)}, *d
    yield 43, [x, zero(x), h, w], {1: x.flip(1)}, (h,), (32,)
    yield 44, [keys, zero(ids), n], {1: keys[:n].int()}, *d
    decay = x.clone()
    decay[order] = x[order] * 0.875 - 0.5 * vec[:, None] * bias
    yield (
        45,
        [x, w, bias, w, vec, torch.tensor([h]), order, 0, 0.5, 0.125, 0, 0],
        {0: decay},
        *hw,
    )
    yield 46, [n, vec, x], {2: x + F.pad(vec[:-1], (1, 0))[:, None]}, (h,), (w,)
    yield 47, [n, w, x, order.float(), zero(x)], {4: x[order]}, *d
    prefix = torch.arange(h + 1, dtype=I32) * w
    col = ids.view(h, w)
    yield (
        48,
        [prefix, zero(col), zero(x), order.int(), h, prefix.clone(), col, x],
        {1: col[order], 2: x[order]},
        (h,),
        (32, 1),
    )
    yield 49, [zero(ids), n], {0: torch.arange(n, dtype=I32)}, *d
    yield 50, [x, h, w, zero(x)], {3: x.sign() * x.abs().mean(0)}, *flat(w)
    unpool = zero(pool).scatter(-1, pool.argmax(-1, keepdim=True), x[..., None])
    yield (
        51,
        [h, cols, zero(cols), dims(2, 0, 1), x, pool, w, zero(pool), 2 * w],
        {7: unpool},
        (1, h),
        (16,),
    )
    yield 52, [zero(x), n, 3.25], {0: torch.full_like(x, 3.25)}, *d
    yield 54, [ids, -7, n], {0: torch.full_like(ids, -7)}, *d
    angles = vec[:, None] * torch.exp(
        -torch.log(torch.tensor(10000.0)) * torch.arange(w // 2) / (w // 2)
    )
    embed = F.pad(torch.cat((angles.cos(), angles.sin()), 1), (0, w % 2))
    yield 55, [vec, zero(x), 4 * w, w, 10000], {1: embed}, (1, h), (16,)
    features = rand(h, w, 3)
    corr = (features * x[..., None] / 3).permute(2, 0, 1).contiguous()
    for i in (56, 122):
        yield (
            i,
            [0, zero(corr), 3, h, w, x, 1, h, w, features, 0, 1, 0, 1, 1],
            {1: corr},
            *flat(3 * n),
        )
    scatter = torch.arange(w, dtype=I32).flip(0).repeat(h, 1)
    yield (
        57,
        [2, None, dims(h, w), scatter, n, dims(h, w), x, 1, 0, zero(x)],
        {9: x.flip(-1)},
        *d,
    )
    ranking = torch.randperm(n, dtype=I32)
    routed = ranking.argsort().int()
    routed[routed >= n - 2] = -1
    yield (
        58,
        [ranking, zero(ranking), h, w, n - 2],
        {1: routed.view(h, w).T.contiguous().flatten()},
        *d,
    )
    yield 59, [im, dy, weight, h, 4, 6, 2, 2, 2, 2], {0: grad}, (h, 1), (4, 2)
    yield 60, [w, h, w, x, y, zero(bias)], {5: (x * y.clamp_max(0)).sum(0)}, *flat(w)
    yield 61, [x, 1.75, shape], {0: x.clone().fill_diagonal_(1.75)}, *d
    yield (
        62,
        [6, w, h, 3, img, pooled],
        {4: img + pooled[:, :, None, None] / n},
        *flat(6),
    )
    lens = torch.arange(h, dtype=I32)
    mask = (torch.arange(w) < lens[:, None, None]).expand(h, w, w).float()
    yield 63, [zero(mask), lens, w], {0: mask}, (h,), (16,)
    added = F.pad(x, (1, 2))
    yield 64, [zero(added), x, n, 1, w + 3, w], {0: added}, *d
    yield (
        66,
        [0.25, -1.5, n, zero(x)],
        {3: (0.25 - 1.5 * torch.arange(n)).reshape_as(x)},
        *d,
    )
    yield (
        67,
        [n, ids, dims(0)],
        {2: ids.sum(dtype=I32).view(1)},
        ((n + 15) // 16,),
        (16,),
    )
    values, positions = x.sort(1)
    k = w // 2 + 1
    pair = positions[:, [k - 1 if w % 2 else k - 2, k - 1]]
    median = x.gather(1, pair).mean(1)
    for i in (69, 81):
        idx = pair if i == 69 else pair[:, 0]
        val = median if i == 69 else values[:, (w - 1) // 2]
        yield (
            i,
            [
                values[:, :k].contiguous(),
                positions[:, :k].contiguous(),
                torch.zeros(h, dtype=L),
                torch.zeros(h, dtype=L),
                -10.0,
                zero(idx),
                zero(vec),
                2.0,
                bool(w % 2),
                h,
                k,
            ],
            {5: idx, 6: val},
            *flat(h),
        )
    yield (
        92,
        [
            values,
            positions,
            torch.zeros(h, dtype=L),
            torch.zeros(h, dtype=L),
            zero(vec),
            bool(w % 2),
            h,
            w,
            w,
            2.0,
            -1.0,
        ],
        {3: pair[:, 0], 4: values[:, (w - 1) // 2]},
        *flat(h),
    )
    yield 70, [ids, zero(ids.long()), n], {1: ids.long()}, *d
    luma = byte(h * 2, w * 2)
    uv = byte(h, w, 2)
    u, v = uv.repeat_interleave(2, 0).repeat_interleave(2, 1).double().unbind(-1)
    u, v = (u - 128, v - 128) if large else (v - 128, u - 128)
    lum = (luma.double() - 16) * 1.164
    rgba = (
        torch.stack(
            [
                lum + 1.596 * v,
                lum - 0.813 * v - 0.391 * u,
                lum + 2.018 * u,
                torch.full_like(lum, 255),
            ],
            2,
        )
        .clamp(0, 255)
        .byte()
    )
    yuv = torch.cat([luma, uv.reshape(h, 2 * w)])
    yield (
        71,
        [yuv, zero(rgba), 2 * h, 2 * w, 4 * n, 4, bool(large)],
        {1: rgba},
        *rect(h * 2, w * 2),
    )
    cropped = torch.cat([luma[2:, 2:], uv[1:, 1:].reshape(h - 1, 2 * w - 2)])
    yield (
        82,
        [
            yuv,
            zero(cropped),
            2 * w,
            2 * h,
            2 * w - 2,
            2 * h - 2,
            2 * w - 2,
            2 * h - 2,
            2,
            2,
        ],
        {1: cropped},
        *flat(4 * n),
    )
    hist = y.abs()
    accum = hist + x.square()
    yield (
        72,
        [n, x, hist, 0.001, 0.5],
        {1: 0.5 * x / (accum.sqrt() + 0.001), 2: accum},
        *d,
    )
    probs = x.softmax(1)
    ref = probs.clone()
    row = torch.arange(h)
    ref[row, lens] -= 1.0
    yield 73, [lens, probs, zero(vec), shape], {1: ref, 2: probs[row, lens].log()}, *hw
    pad = torch.arange(2 * h + 1, dtype=I32) // 2 * w
    pad[1::2] += lens
    yield 74, [zero(pad), lens, h, w], {0: pad}, (1,), (16,), pad.numel() * 4
    yield 75, [x, n, y, 0.25, 1.25], {0: torch.where(y < 0.25, 0.0, x * 1.25)}, *d
    attention = rand(h, w, 2, 4)
    bns = attention.transpose(1, 2).contiguous()
    bns[0] = 0
    yield (
        78,
        [attention, zero(bns), lens, w, 2, 4, attention.numel()],
        {1: bns},
        *flat(attention.numel()),
    )
    padded = F.pad(x.repeat_interleave(2, 0), (0, 0, 0, 2))
    yield 83, [x, zero(padded), h, w, 2 * h + 2, 2], {1: padded}, *rect(2 * h + 2, w)
    yield 84, [zero(x), x, shape, shape.clone()], {0: x}, *hw
    hist = 0.5 * y + 0.125 * x
    yield 85, [n, x, y, 0.5, 0.125], {1: 1.5 * hist - 0.5 * y, 2: hist}, *d
    yield 86, [n, x, y, dest, zero(x)], {4: dest * x + (1 - dest) * y}, *d
    packed = (positions << 32) + 17
    top = positions[:, :2].float()
    yield (
        88,
        [packed, values, zero(top), zero(top), w, h, 2],
        {2: top, 3: values[:, :2]},
        *flat(h * 2),
    )
    yy, xx = torch.meshgrid(
        torch.arange(h) * 4 + 2, torch.arange(w) * 4 + 2, indexing="ij"
    )
    pred = rand(4, h, w) * 0.05
    cx, cy = xx + pred[0] * 3, yy + pred[1] * 3
    dx, dy = pred[2:].exp() * 1.5
    boxes = torch.stack(
        [
            (cx - dx).clamp_min(0),
            (cy - dy).clamp_min(0),
            (cx + dx).clamp_max(w * 4 - 1),
            (cy + dy).clamp_max(h * 4 - 1),
        ],
        -1,
    )
    yield (
        89,
        [
            None,
            pred,
            1,
            h * 4,
            w * 4,
            h,
            w,
            1.0,
            4,
            torch.tensor([3.0]),
            1,
            torch.ones(1),
            1,
            0.25,
            x,
            zero(boxes),
        ],
        {15: boxes},
        *d,
    )
    yield 90, [x > 0, zero(x), n, -1e4], {1: torch.where(x > 0, 0.0, -1e4)}, *d
    yield 91, [n, 1, 1, x, y, zero(x)], {5: x * y}, *d
    pix = byte(h, w)
    border = F.pad(pix, (2, 1, 1, 2), value=45)
    yield (
        94,
        [pix, zero(border), h, w, h + 3, w + 3, 1, 2, 2, 1, np.uint8(45)],
        {1: border},
        *d,
    )
    yield 95, [lens, h, dims(0)], {2: dims(h - 1)}, *flat(h)
    same = torch.where(x > 0, x, y)
    yield 96, [x, same, zero(x), shape, w, w], {2: (x == same).float()}, *hw
    norm = F.avg_pool3d(img.square(), (3, 1, 1), 1, (1, 0, 0)) * 3 * 0.2 + 1.0
    yield 162, [n * 2, img, 2, 3, h, w, 3, 0.2, 1.0, zero(img)], {9: norm}, *flat(2 * n)
    grad_out = rand(*img.shape)
    activ = img * norm.pow(-0.75)
    accum = F.avg_pool3d(grad_out * activ / norm, (3, 1, 1), 1, (1, 0, 0)) * 3
    back = grad_out * norm.pow(-0.75) - 0.3 * img * accum
    yield (
        97,
        [
            n * 2,
            img,
            activ.detach(),
            norm,
            grad_out,
            2,
            3,
            h,
            w,
            3,
            -0.75,
            0.3,
            zero(img),
        ],
        {12: back},
        *flat(2 * n),
    )
    yield 98, [n, x, y, zero(x), zero(x)], {3: y - x, 4: (y - x).square()}, *d
    yield 99, [zero(x.T.contiguous()), x, zero(ic), h, w], {0: x.T}, *d
    # tmp in this source is thread-local and only lane zero initializes it.
    yield 100, [vec, x, 0.5, w, w], {1: x + 0.5 * vec[:, None]}, (h,), (1,)
    bias_mask = rand(h, 1, w, w)
    bias_mask[:, 0, 0] = -1e4
    mask_out = attention.clone()
    mask_out[0] = 0
    mask_out[:, 0] = 0
    yield (
        102,
        [attention, bias_mask, lens, h, 2, w, w, 4, False, False, h, 1, -1e3],
        {0: mask_out},
        *flat(h * 2 * w),
    )
    yield 103, [ids, -71, n], {0: torch.full_like(ids, -71)}, *d
    yield (
        104,
        [zero(x), vec, probs, lens.float(), h, w, 1, -1],
        {0: ref * vec[:, None]},
        ((n + 127) // 128,),
        (128,),
    )
    yield 105, [zero(x), x, shape, w], {0: x.sigmoid()}, *hw
    colmat = rand(2 * 4, (h - 1) * (w - 1))
    folded = F.fold(colmat, (h, w), kernel_size=2)
    yield (
        106,
        [n * 2, colmat, h, w, 2, 2, 2, 0, 0, 1, 1, 1, 1, h - 1, w - 1, zero(folded)],
        {15: folded},
        *flat(n * 2),
    )
    p = x.sigmoid()
    target = (y > 0).float()
    err = F.binary_cross_entropy(p, target, reduction="none")
    yield 107, [n, p, target, zero(x), zero(x)], {3: target - p, 4: err}, *d
    windows = rand(2, 4, 6, w)
    shifted = (
        windows.roll((-1, -1), (1, 2))
        .view(2, 2, 2, 3, 2, w)
        .transpose(2, 3)
        .contiguous()
    )
    yield (
        108,
        [zero(shifted), windows, 2, 4, 6, w, 1, 2],
        {0: shifted},
        (6, 4, 2),
        (16,),
    )
    keep = byte(h).remainder(2)
    output = zero(x).index_add_(0, order, x * keep[:, None])
    yield 109, [order.float(), x, zero(x), keep, 1, w, h, n], {2: output}, *d
    bigger = x.repeat_interleave(2, 0).repeat_interleave(2, 1)
    yield (
        110,
        [1, 2.0, dims(2 * w, 2 * h), x, w, n, zero(bigger), 2 * w, 4 * n],
        {6: bigger},
        *rect(2 * h, 2 * w),
    )
    yield 111, [ic, zero(col), w], {1: -ic.repeat(h, 1)}, (h,), (16,)
    yield 112, [zero(ids), keys, n], {0: (keys[:n] >> 32).int()}, *d
    yield 113, [x > 0, zero(x.long()), n], {1: (x > 0).long()}, *d
    yield 114, [zero(x), x.abs(), 1.5, shape, w], {0: x.abs().pow(1.5)}, *hw
    den = y.abs() + 0.1
    yield 115, [n, x, den, zero(x)], {3: x / den}, *d
    yield 116, [n, -0.75, x, 1], {2: -0.75 * x}, *d
    yield (
        117,
        [x, zero(x), order.int(), zero(lens), h, h, w],
        {1: x[order], 3: order.argsort().int()},
        (h,),
        (8,),
    )
    yield (
        118,
        [h, cols, zero(cols), dims(2, 0, 1), x, w, zero(pool), 2 * w],
        {6: x.unsqueeze(-1).repeat(1, 1, 2) * 0.5},
        (1, h),
        (16,),
    )
    yield 119, [n, 0.75, torch.zeros(n)], {2: torch.arange(n) + 0.75}, *d
    tiles = 4 if large else 1
    bits = torch.randint(2, (16 * tiles, h), dtype=I32)
    pack = (
        bits.T.reshape(h, tiles, 2, 4, 2).permute(0, 3, 1, 2, 4).repeat(1, 1, 1, 1, 2)
    )
    packed_mask = (
        (pack.reshape(h, 4, -1).long() @ (1 << torch.arange(8 * tiles)))
        .int()
        .repeat(1, 8)
    )
    yield (
        120,
        [1, 1, 16 * tiles, bits, zero(packed_mask)],
        {4: packed_mask},
        (1, h),
        (32,),
        64 * tiles,
    )
    yield 123, [x, den, shape, w], {0: x / den}, *hw
    yield 124, [n, x, ids, 32, 2.0, zero(x)], {5: x * (ids.view(h, w) > 32) * 2}, *d
    yield 125, [n, x, 1.0, target, 0.5], {1: x * (1 - 0.5 * target)}, *d
    cut = F.pad(x + bias, (0, 0, 1, 0))
    yield 126, [x, zero(cut), bias, h, w, h, True], {1: cut}, *d
    stack = rand(h, 2, w)
    yield (
        127,
        [zero(x), stack, n * 2, w * 2, h, w, 1, 1],
        {0: stack[:, 0] + stack[:, 1].roll(1, 0)},
        *flat(n * 2),
    )
    rois = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    crops = F.interpolate(img, size=(h + 1, w + 2), mode="bilinear", align_corners=True)
    yield (
        128,
        [crops.numel(), img, rois, 1, 2, h, w, h + 1, w + 2, 3, -1.0, zero(crops)],
        {11: crops},
        *flat(crops.numel()),
    )
    yield 129, [x, lens, h, w], {0: x * (lens[:, None] > 0)}, *d
    yield 130, [zero(square), bias, 0, w, w + 1, 1], {0: bias.diag()}, *flat(w)
    counts = F.pad(lens, (0, 1), value=37)
    sparse = torch.where(torch.arange(w) < lens[:, None], col, -1)
    yield (
        131,
        [h, n, prefix, counts, col],
        {3: F.pad(lens, (0, 1)), 4: sparse},
        (h,),
        (8,),
    )
    yield (
        132,
        [x, shape, 0.25, w, zero(x)],
        {4: torch.where(x >= 0, x.clamp_min(0.25), x.clamp_max(-0.25))},
        (1, 1),
        (w, h),
    )
    yield 133, [n, x, y, zero(x)], {3: x * (1 - y * y)}, *d
    variance = vec.abs() + 0.1
    yield (
        134,
        [batch, variance, 2, h, w, zero(vec)],
        {5: -batch.sum((0, 2)) / (variance + 1e-5).sqrt()},
        *flat(h),
    )
    yield 135, [x, 0.25, n], {0: x + 0.25}, *d
    yield 136, [square, 0.5, w, w], {0: square.clone().fill_diagonal_(0.5)}, *flat(w)
    yield 137, [n, w, x, variance, zero(x)], {4: x / variance[:, None]}, *d
    yield 140, [zero(x), x, shape, w], {0: F.softplus(x, threshold=10)}, *hw
    yield 141, [n, x, zero(x)], {2: x.tanh()}, *d
    yield (
        142,
        [batch, batch.mean((0, 2)), 2, h, w, zero(vec)],
        {5: batch.var((0, 2))},
        *flat(h),
    )
    mapping = torch.full((n * 2,), -1, dtype=I32)
    seq = torch.arange(n, dtype=I32)
    inverse = mapping.clone()
    inverse[::2] = seq
    yield 143, [mapping, seq, n], {0: inverse}, *d
    yield (
        144,
        [
            h,
            pool.amax(-1),
            pool,
            cols,
            zero(cols),
            dims(2, 0, 1),
            x,
            w,
            zero(pool),
            2 * w,
        ],
        {8: unpool},
        (1, h),
        (16,),
    )
    yield (
        145,
        [batch, zero(batch), 2, h, w],
        {1: batch.transpose(1, 2).contiguous().view_as(batch)},
        *flat(n * 2),
    )
    yield 146, [ir, zero(col), w], {1: -ir[:, None].expand_as(col)}, (h,), (8,)
    yield 147, [x, y, shape, w], {0: x.maximum(y)}, *hw
    yield 148, [n, x.abs(), 0.75, zero(x)], {3: x.abs().pow(0.75)}, *d
    # The source guards idx > m*n, so use a grid of exactly m*n lanes.
    yield 149, [stack, zero(x), h, w, 2, 1], {1: stack[:, 1]}, (h,), (w,)
    yield (
        151,
        [zero(packed), w, h],
        {0: (torch.arange(w) << 32) + torch.arange(h)[:, None]},
        *d,
    )
    yield (
        152,
        [boxes, n, w, h],
        {0: boxes[..., [1, 0, 3, 2]] / torch.tensor([h - 1, w - 1, h - 1, w - 1])},
        *d,
    )
    yield 153, [ids, n], {0: zero(ids)}, (1,), (8,)
    gain = rand(w)
    yield (
        154,
        [zero(x), x, shape, w, bias, gain],
        {0: x * torch.where(x > 0, bias, gain)},
        *hw,
    )
    yield 155, [n, x, y, 0.5, 0.125], {1: hist, 2: hist}, *d
    extra = rand(h + 1, w)
    mixed = torch.cat([gain[None], x + bias]) + extra
    yield (
        156,
        [x, zero(extra), bias, gain, extra, h + 1, w, h + 1, True],
        {1: mixed},
        *flat(extra.numel()),
    )
    yield (
        157,
        [n * 2, batch, w, h, 2, 1, zero(batch)],
        {6: batch.transpose(1, 2).contiguous().view_as(batch)},
        *flat(n * 2),
    )
    yield 158, [bias, x, 0.25, w, h], {1: x + 0.25 * bias}, *flat(w)
    yield 161, [x, 0.375, shape], {0: x + 0.375}, *hw
    # Use complete, non-overlapping 2x2 windows for both gradient kernels.
    even = rand(1, 2, 4, 6)
    peaks, pos_idx = F.max_pool2d(even, 2, 2, return_indices=True)
    global_idx = pos_idx + torch.arange(2).view(1, 2, 1, 1) * 24
    back = F.max_unpool2d(peaks, pos_idx, 2, 2, output_size=even.shape)
    yield (
        163,
        [48, 4, 6, 2, 2, 2, 0, peaks, zero(even), global_idx.int()],
        {8: back},
        *flat(48),
    )

    def nhwc(v):
        return v.permute(0, 2, 3, 1).contiguous()

    yield (
        165,
        [
            zero(nhwc(even)),
            nhwc(peaks),
            nhwc(even),
            nhwc(peaks).clone(),
            1,
            2,
            6,
            4,
            48,
            3,
            2,
            12,
            2,
            2,
            2,
            2,
        ],
        {0: nhwc(back)},
        *flat(12),
    )
    best = x.argmax(1)
    yield 166, [h, w, x, best.int(), zero(x)], {4: x * F.one_hot(best, w)}, *d
    yield 167, [x, y, n], {0: x * y}, *d
    yield 168, [n, x.abs(), zero(x)], {2: x.abs().sqrt()}, *d
    lookup = torch.randint(h, (4, h), dtype=I32)
    padding = lens % 3
    pos_emb = rand(4, w)
    yield (
        169,
        [zero(x), x, pos_emb, lookup, padding, lens, h, w, 3, h, h, 0, 0.25],
        {0: x[lookup[-1]] * 0.25 + pos_emb[3 - padding]},
        *d,
    )
    yield 170, [batch, vec, h, w], {0: batch * vec[None, :, None]}, (1, h, 2), (16,)
    yield (
        171,
        [best.float() + 1, x, zero(vec), h, w, True],
        {0: best.float(), 2: x.amax(1)},
        *flat(h),
    )
    yield 173, [h, w, x, w, zero(x), w], {4: x.square()}, *hw
    yield 174, [n, order.float(), x, h, w, h, zero(x)], {6: x[order]}, *d
    delta = rand(*batch.shape)
    mean = batch.mean((0, 2))
    dv = (
        (delta * (batch - mean[None, :, None])).sum((0, 2))
        * (-0.5)
        * (variance + 1e-5).pow(-1.5)
    )
    yield 176, [batch, delta, mean, variance, 2, h, w, zero(vec)], {7: dv}, *flat(h)
    yield 177, [x, zero(x), n], {1: x}, *d
    yield 178, [zero(ir), ic, col, w], {0: (col * ic).sum(1, dtype=I32)}, (h,), (1,)
    yield 179, [x, 0.5, shape], {0: x * 0.5}, *hw
    yield (
        180,
        [12, even, 1, 2, 4, 6, 2, 3, 2, 2, 2, 2, 0, 0, zero(peaks)],
        {14: F.avg_pool2d(even, 2)},
        *flat(12),
    )
    coarse = rand(2, 8, h, w)
    fine = F.pixel_shuffle(
        coarse.reshape(2, 4, 2, h, w).transpose(1, 2).reshape_as(coarse), 2
    )
    yield (
        182,
        [coarse.numel(), coarse, w, h, 8, 2, 2, 1, zero(fine)],
        {8: fine},
        *flat(fine.numel()),
    )
    onehot = F.one_hot(order, h).T.float().contiguous()
    yield 183, [order.float(), zero(onehot), h, h, h], {1: onehot}, *flat(h)
    yield 184, [x, y, order.int(), shape, w], {0: x * y[order]}, *hw
    hnew = 0.75 * y.abs() + 0.25 * x.square()
    yield (
        185,
        [n, x, y.abs(), 0.75, 0.001, 0.5],
        {1: 0.5 * x / (hnew.sqrt() + 0.001), 2: hnew},
        *d,
    )
    heads = rand(2, 3, w, w)
    target_heads = torch.zeros(2, 2, 3, w, w)
    target_heads[:, 0] = heads
    yield 186, [zero(target_heads), heads, 2, 2, 3, w], {0: target_heads}, (2, 3), (16,)
    yield (
        187,
        [n, x, y, zero(x), zero(x)],
        {3: (y - x).clamp(-1, 1), 4: 2 * F.smooth_l1_loss(x, y, reduction="none")},
        *d,
    )
    yield 188, [x, 1.5, n], {0: torch.full_like(x, 1.5)}, *d
    splice = torch.cat([x[(row + a).clamp(0, h - 1)] for a in [-1, 0, 1]], 1)
    yield (
        189,
        [zero(splice), x, dims(-1, 0, 1), dims(h, 3 * w, 3 * w), shape],
        {0: splice},
        *rect(h, 3 * w),
    )
    s = (y * 0.75).sigmoid()
    yield (
        190,
        [n, x, y * s, s, zero(x), 0.75],
        {4: x * (s + 0.75 * y * s * (1 - s))},
        *d,
    )
    yield 191, [target, zero(target), 2, n], {1: 1e4 * (target - 1)}, *d
    yield 192, [n, x, 1, y, 1], {3: x * y}, *d
    sub = x.clone()
    sub.flatten()[w] -= 1
    yield 193, [x, w, n], {0: sub}, *d
    perm = torch.randperm(w, dtype=I32)
    yield 194, [zero(x), x, perm, shape, shape.clone()], {0: x[:, perm]}, *hw
    yield 195, [n, x, y, zero(x)], {3: x + y}, *d
    yield (
        197,
        [n * 2, batch, mean, variance, 2, h, w],
        {1: (batch - mean[None, :, None]) / (variance + 1e-5).sqrt()[None, :, None]},
        *flat(n * 2),
    )
    yield (
        198,
        [prefix, col, zero(col), h, 100],
        {2: col + 100 * lens[:, None]},
        *flat(h),
    )
    yield 199, [x, y, perm, shape, w], {0: x + y[:, perm]}, *hw
