"""Real upstream kernels using shared memory, insertions and reductions."""

import torch


def blocks(large):
    I = torch.int32
    L = torch.int64
    size = 16 if large else 8
    frames = 2 if large else 1
    patterns = torch.randn(2, size, size)
    frames_t = torch.randn(frames, size, size)
    expected = torch.einsum("fij,bij->fb", frames_t, patterns)
    yield (
        18,
        {},
        [
            patterns,
            torch.zeros(4, dtype=I),
            frames_t,
            torch.zeros_like(expected),
            2,
            1,
            frames,
            size,
            size,
            size,
            True,
        ],
        3,
        expected,
        (2, 1),
        (frames * 32,),
        size * size * 4,
    )

    # One key per bucket. The source uses open addressing, so the
    # exact locations of colliding insertions may depend on lane order.
    count = 32
    loc = {}
    for key in range(1, 105):
        loc.setdefault(((key * 2654435761) >> 32) & (count - 1), key)
        if len(loc) == (15 if large else 6):
            break
    keys = torch.tensor(list(loc.values()), dtype=L)
    vals = torch.full((count,), -1, dtype=I)
    target = torch.full((count,), -1, dtype=L)
    for j, (slot, key) in enumerate(loc.items()):
        vals[slot] = j
        target[slot] = key
    yield (
        70,
        {},
        [
            keys,
            torch.full_like(target, -1),
            torch.full_like(vals, -1),
            len(keys),
            count,
        ],
        (1, 2),
        (target, vals),
        (1,),
        (32,),
    )

    m = 7 if large else 5
    sets = torch.randint(1, 2**20, (m,), dtype=L)
    ref = torch.zeros(m + 1, dtype=L)
    for s in range(1 << m):
        bits = 0
        for j, a in enumerate(sets):
            if (s >> j) & 1:
                bits |= a.item()
        score = (bits.bit_count() << m) | int(f"{s:0{m}b}"[::-1], 2)
        ref[s.bit_count()] = max(score, ref[s.bit_count()].item())
    yield (
        152,
        {},
        [sets, torch.zeros_like(ref), torch.zeros(1, dtype=I), m, 1],
        (1, 2),
        (ref, torch.tensor([1 << m], dtype=I)),
        ((1 << m) // 32,),
        (32,),
    )

    parents = torch.tensor([0, 1, 2, 2], dtype=I)
    yield (
        188,
        {},
        [
            torch.tensor([0, 1], dtype=I),
            torch.tensor([3, 3], dtype=I),
            torch.tensor([2, 0], dtype=I),
            torch.tensor([1, 0], dtype=I),
            2,
            parents,
            torch.zeros(1, dtype=I),
        ],
        (5, 6),
        (torch.tensor([0, 1, 0, 2], dtype=I), torch.ones(1, dtype=I)),
        (1,),
        (32,),
    )

    offset = 0.5 if large else 1.0
    q = torch.tensor([[offset, 0.0, 2.0, 2.0, 0.0], [9.0, 0.0, 2.0, 2.0, 0.0]])
    b = torch.tensor([[0.0, 0.0, 2.0, 2.0, 0.0]])
    expected = torch.tensor([[(2 - offset) / (2 + offset), 0.0]])
    yield (
        104,
        {},
        [q, b, 2, 1, torch.zeros_like(expected), -1],
        4,
        expected,
        (1, 1),
        (64,),
    )
    yield (
        104,
        dict(repair_sort=True),
        [q, b, 2, 1, torch.zeros_like(expected), -1],
        4,
        expected,
        (1, 1),
        (64,),
    )
