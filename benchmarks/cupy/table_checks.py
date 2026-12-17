"""Launch the six formerly rejected pointer-table kernels with explicit members."""

import torch


def tables(large):
    I = torch.int32
    r = torch.randn
    n = 19 if large else 5
    k = 9
    a, b, c = [tuple(r(n, k) for _ in range(2)) for j in range(3)]
    zeros = tuple(torch.zeros_like(x) for x in a)
    yield (
        20,
        {},
        [a, b, zeros, 2, n, k],
        2,
        tuple(x + y for x, y in zip(a, b)),
        ((n + 7) // 8, 2, 2),
        (8, 8),
    )
    ref = torch.logsumexp(torch.stack(a) + torch.stack(b) + torch.stack(c), dim=-1)
    yield 166, {}, [a, b, c, torch.zeros_like(ref), 2, n, k], 3, ref, (1, 1, 2), (32,)

    kinds = torch.tensor([6, 7], dtype=I)
    offsets = torch.tensor([0, n, n + 7], dtype=I)
    flags = torch.zeros(2, dtype=I)
    values = (r(n).half(), r(7))
    vec = torch.cat([x.float() for x in values])
    yield (
        180,
        {},
        [
            torch.zeros_like(vec),
            7,
            offsets,
            values,
            kinds,
            offsets.clone(),
            flags,
            flags.clone(),
            -1,
            n + 7,
            2,
        ],
        0,
        vec,
        (1,),
        (32,),
    )
    yield (
        2,
        {},
        [
            tuple(torch.zeros_like(x) for x in values),
            kinds,
            offsets,
            vec,
            7,
            offsets.clone(),
            flags,
            flags.clone(),
            -1,
            1,
            n + 7,
            2,
        ],
        0,
        values,
        (1,),
        (32,),
    )

    values = tuple(torch.randint(1, 19, (n, 3), dtype=I) for _ in range(2))
    maps = tuple(torch.randperm(n, dtype=I) for _ in range(2))
    shifts = torch.tensor([1, 2, 3], dtype=I)
    ref = (values[0][maps[0]] * values[1][maps[1]] * shifts % 101).long()
    yield (
        6,
        {},
        [values, maps, torch.zeros_like(ref), shifts, 2, 3, 101, 1, n],
        2,
        ref,
        ((n * 3 + 31) // 32,),
        (32,),
    )

    scores = (torch.rand(n), torch.rand(3))
    boxes = (r(n, 4), r(3, 4))
    points = (r(n, 5, 2), r(3, 5, 2))
    ref = torch.zeros(n + 3, 15)
    for start, score, box, landmarks, stride in zip(
        (0, n), scores, boxes, points, (16, 32)
    ):
        for j, s in enumerate(score):
            row = ref[start + j]
            row[4] = s
            if s < 0.5:
                continue
            y, x = divmod(j, 320 // stride)
            origin = torch.tensor([x, y]) * stride
            row[:2] = origin - stride * box[j, :2]
            row[2:4] = origin + stride * box[j, 2:]
            row[5:] = (origin + stride * landmarks[j]).flatten()
    yield (
        136,
        {},
        [
            scores + boxes + points,
            torch.tensor([0, n], dtype=I),
            torch.tensor([16, 32], dtype=I),
            2,
            1,
            n + 3,
            torch.zeros_like(ref),
        ],
        6,
        ref,
        (1,),
        (32,),
    )
