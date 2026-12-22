"""Numerical controls for extended compiler profiles."""

import math

import torch


def uniforms(seed):
    mask = (1 << 32) - 1
    a = (1099087573 * ((seed & mask) ^ 0xAAD26B49)) & mask
    b = (2591861531 * ((seed >> 32) ^ 0xF7DCEFDD)) & mask
    state = [
        (123456789 + a) & mask,
        362436069 ^ a,
        (521288629 + b) & mask,
        88675123 ^ b,
        (5783321 + a) & mask,
    ]
    for j in range(1, 100):
        last = state[-1]
        first = state.pop(0)
        t = first ^ (first >> 2)
        state.append((last ^ (last << 4) ^ t ^ (t << 1)) & mask)
        value = (state[-1] + 6615241 + a + b + j * 362437) & mask
        yield (float(torch.tensor(value, dtype=torch.float32)) + 0.5) * 2**-32


def extra(mode):
    n = 11 if mode else 7
    f = torch.randn(2, n)
    d = torch.randn(2, n, dtype=torch.float64)
    table = (
        f,
        0,
        2,
        0,
        0,
        1,
        4,
        n * 4,
        d.view(torch.int64),
        0,
        2,
        1,
        3,
        1,
        8,
        n * 8,
        0x3FC00000,
        2,
        1,
        0,
        0,
        0,
        0,
        0,
        45,
        2,
        1,
        1,
        0,
        0,
        0,
        0,
    )
    ff = torch.cat((f, torch.full((1, n), 1.5)))
    ii = torch.cat((d.int(), torch.full((1, n), 45, dtype=torch.int32)))
    yield (
        0,
        {},
        [n, table, torch.zeros_like(ff), torch.zeros_like(ii)],
        (2, 3),
        (ff, ii),
        (1, 4),
        (32,),
    )

    for i in (50, 179):
        prob = torch.zeros(2, 28)
        prob[0, 1] = 3
        prob[1, 0] = 2 if mode else 1
        mass = torch.full((28,), 10.0)
        mass[:2] = torch.tensor([0.0, 1.0])
        locks = torch.zeros(2, 3, dtype=torch.int32)
        locks[0] = 1
        final = locks.clone()
        final[1, 1:] = 1
        dp = torch.zeros(2, 3)
        dp[1, 1:] = torch.tensor([3.0, 4.0 + mode])
        dp_mass = (dp > 0).float()
        ans = torch.zeros(2, 3, 3, dtype=torch.int32)
        ans[1, 1:, 1] = 1
        args = [
            prob,
            torch.zeros_like(ans),
            mass,
            torch.zeros_like(dp),
            torch.zeros_like(dp),
            locks,
            90.0,
            2,
            1.0,
            0.001,
        ]
        if i == 179:
            args.extend((28, torch.zeros(28, 28), torch.zeros(28)))
        yield i, {}, args, (1, 3, 4, 5), (ans, dp, dp_mass, final), (2,), (3,)

    a = torch.randn(n, n)
    neighbors = torch.nn.functional.unfold(a.double()[None, None], 3, padding=1)[0]
    mask = torch.nn.functional.unfold(torch.ones_like(a)[None, None], 3, padding=1)[0]
    mask[4] = 0
    mean = (neighbors * mask).sum(0) / mask.sum(0)
    var = (((neighbors - mean) ** 2 * mask).sum(0) / mask.sum(0)).float().view_as(a)
    diff = a - mean.float().view_as(a)
    snr = diff / var.sqrt()
    high = torch.nn.functional.max_pool2d(a[None], 3, 1, 1)[0]
    ref = (
        snr,
        diff.relu(),
        var,
        (snr > 0.5).byte(),
        ((high == a) & (snr > 1.0) & (diff > 0.5)).byte(),
    )
    yield (
        73,
        {},
        [
            a,
            torch.ones_like(a),
            n,
            n,
            1,
            1,
            1.0,
            0.5,
            0.0,
            0.5,
            *(torch.zeros_like(x) for x in ref),
        ],
        tuple(range(10, 15)),
        ref,
        ((n * n + 31) // 32,),
        (32,),
    )

    x, y, z = torch.rand(3, n) + 0.5
    radius = (x * x + y * y + z * z).sqrt()
    rho = (x * x + y * y).sqrt()
    b = complex(0.4, 0.2)
    phase = complex(0.3, -0.4)
    factor = -1j if mode else 1j
    xi = (
        (radius.sin() - factor * radius.cos()) / radius
        - radius.cos()
        - factor * radius.sin()
    )
    et = -1.5j * b * xi * x / rho / radius
    ep = 1.5j * b * xi * (-z / radius) * y / rho / radius
    old = tuple(torch.randn(n, 2) for _ in range(3))
    ref = tuple(
        v + torch.view_as_real(phase * u) for v, u in zip(old, (et * 0, et, ep))
    )
    inputs = [
        x,
        y,
        z,
        0.0,
        0.0,
        0.0,
        1.0,
        torch.tensor([phase.real, phase.imag]).view(torch.int64),
        torch.zeros(2),
        torch.zeros(2),
        torch.tensor([0.0, b.real]),
        torch.tensor([0.0, b.imag]),
        2,
        n,
        mode,
        False,
        *old,
    ]
    yield 84, {}, inputs, (16, 17, 18), ref, (1,), (32,)

    seed = (1 << 36) + 521 if mode else 11
    walks = torch.empty(n, 12, dtype=torch.int32)
    links = torch.randint(0, n, (n, 4), dtype=torch.int32)
    for tid in range(n):
        node = tid
        walks[tid, 0] = node
        for j, r in zip(range(1, 12), uniforms(seed + tid)):
            node = links[node, int(r * 4)].item()
            walks[tid, j] = node
    yield (
        105,
        {},
        [
            torch.arange(n + 1, dtype=torch.int32) * 4,
            links,
            torch.ones(n, 4),
            torch.zeros_like(links),
            torch.zeros_like(walks),
            n,
            12,
            seed,
        ],
        4,
        walks,
        (1,),
        (32,),
    )

    x = torch.randn(n, 3)
    m = torch.randint(-4096, 4096, (n, 3))
    phase = x.double() @ m.double().T
    yield (
        141,
        {},
        [x, m, torch.zeros_like(a), torch.zeros_like(a), n, n],
        (2, 3),
        (phase.cos().float(), phase.sin().float()),
        ((n * n + 31) // 32,),
        (32,),
    )

    size = 2 + mode
    s, mu = torch.rand(2, size, size, size)
    ref = s.clone()
    tail = (slice(1, None),) * 3
    ref[:-1, :-1, :-1] += s[tail] * (-mu[tail] * math.sqrt(3)).exp()
    yield (
        154,
        {},
        [s, mu, torch.zeros_like(s), -torch.ones(3), torch.ones(3), size, size, size],
        2,
        ref,
        (1,),
        (4, 4, 4),
    )


def wide_launches(mode, *, solver_vectors=None):
    import numpy as np

    def buffers(pattern, size):
        return [
            torch.zeros(
                size,
                dtype={
                    "b": torch.uint8,
                    "h": torch.float16,
                    "i": torch.int32,
                    "l": torch.int64,
                }[k],
            )
            for k in pattern
        ]

    count = 3 if mode else 1
    dim = 5 if mode else 2
    inputs = (
        buffers("bbhlh", 41)
        + [np.uint16(0)]
        + buffers("hh", 41)
        + [0]
        + buffers("ll", 41)
        + [count, 1, dim, count]
    )
    outputs = buffers("ibbbi", 4 * count) + buffers("i", 18 * count) + buffers("il", 1)
    ref = tuple(t.clone() for t in outputs)
    ref[0][:count] = torch.arange(count)
    ref[1][:count] = dim
    ref[3][: 4 * count] = 255
    ref[5].view(count, 18)[:, :dim] = 2 ** torch.arange(dim)
    ref[6][0] = count
    yield 11, {}, inputs + outputs, tuple(range(15, 23)), ref, (1,), (64,)

    # Use slots below the search threshold. Check the discarded slot
    # markers, untouched payload and the three block reductions.
    inputs = (
        [0, count]
        + buffers("bibbbii" + "llllhlhl", 504)
        + [np.uint16(0), np.uint16(0)]
        + buffers("hhhhhllhllhh", 504)
    )
    inputs.extend(
        [
            0,
            *buffers("b", 1),
            0,
            np.uint8(0),
            *buffers("h", 160),
            2,
            *buffers("ibb", 1),
            0,
        ]
    )
    inputs[4].fill_(6 if mode else 3)
    outputs = buffers("biiliihhl", 8)
    for x in outputs:
        x.fill_(1)
    ref = tuple(t.clone() for t in outputs)
    ref[0][:count] = 0
    ref[6][:count] = 0
    yield 163, {}, inputs + outputs, tuple(range(41, 50)), ref, (1,), (128,)

    # Separate repair experiment, diagonal unit pressure, nonconstant density.
    n = 6 if mode else 4
    if solver_vectors is None:
        rho = torch.rand(n, n, n) + 1.0
        q = torch.randn(n, n, n, 4)
    else:
        rho, q = solver_vectors
        assert rho.shape == (n, n, n) and q.shape == (n, n, n, 4)
    pressure = torch.zeros(n, n, n, 6)
    pressure[..., [0, 3, 5]] = 1.0
    r = torch.full_like(rho, -80.0 if mode else 80.0)
    idx = (slice(1, -1),) * 3
    grad = (
        torch.stack([rho.roll(-1, j) - rho.roll(1, j) for j in range(3)]).norm(dim=0)
        * 0.5
    )
    force = 0.001 * (
        1.5 * rho.log() + 0.5 * q[..., :3].square().sum(-1) + 0.25 * r.square() / 9
    )
    lim = 5.0 / rho.square() * (1 + 1.8 * force) / (1 + 8 * grad)
    expected = r.clone()
    expected[idx] = r.sign()[idx] * lim[idx]
    refp = pressure.clone()
    refp[idx][..., [0, 3, 5]] = (
        (1.0 + 3e-7 * (1 + 25 * force[idx])).pow(0.334).unsqueeze(-1)
    )
    args = (
        [rho, None, None, None, q, pressure, r]
        + [None] * 7
        + [rho.clone(), pressure.clone(), n, 0.0, 1.0, 0.001]
    )
    yield (
        5,
        dict(snapshot=True),
        args,
        (0, 4, 5, 6),
        (rho, q, refp, expected),
        (1, 1, (n + 3) // 4),
        (n, n, 4),
    )
