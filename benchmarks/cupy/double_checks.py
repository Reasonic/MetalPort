"""Transport doubles as exact MPS int64 bit views. References run in CPU FP64."""

import torch


def words(x):
    return x.contiguous().view(torch.int64)


def doubles(large):
    I, L = torch.int32, torch.int64

    def iv(*xs):
        return torch.tensor(xs, dtype=I)

    def lv(*xs):
        return torch.tensor(xs, dtype=L)

    m = 5 if large else 3
    x = torch.randn(m, m, dtype=torch.float64)
    y = words(x.flip(0))
    yield (
        64,
        {},
        [
            (words(x),),
            (torch.zeros_like(y),),
            iv(m),
            iv(m),
            iv(m),
            iv(m),
            lv(0),
            torch.arange(m, dtype=I),
            torch.arange(m - 1, -1, -1, dtype=I),
            m,
            0,
        ],
        1,
        (y,),
        (1,),
        (32,),
    )
    coef = torch.tensor([[1.25, -2.125]], dtype=torch.float64)
    out = torch.zeros(2, dtype=I)
    yield (
        7,
        {},
        [
            2,
            1,
            iv(1, 3),
            torch.arange(8, dtype=I),
            iv(2, -1, 0, -1),
            words(coef),
            out,
            out.clone(),
            torch.zeros(2, 2, dtype=L),
        ],
        (6, 7, 8),
        (iv(4, 6), iv(0, 1), words(torch.cat([coef, -coef]))),
        (1,),
        (32,),
    )
    # Small integer components make all intermediate products exact.
    z = torch.randint(-9, 10, (m, 3, 3, 2)).double()
    c = torch.view_as_complex(z)
    for width, i in [(2, 172), (3, 30)]:
        ids = torch.arange(width, dtype=I)
        start = [ids, iv(0), iv(1)] if width == 2 else [ids, ids.clone()]
        args = start + [
            ids.clone(),
            0,
            width,
            m,
            1,
            3,
            3,
            words(z),
            torch.zeros(m, 2, dtype=L),
        ]
        sub = c[:, :width, :width]
        # Leibniz expansion avoids pivoting and float roundoff.
        import itertools

        expected = torch.zeros(m, dtype=torch.complex128)
        for perm in itertools.permutations(range(width)):
            term = torch.ones_like(expected)
            for j, k in enumerate(perm):
                term *= sub[:, j, k]
            inversions = sum(x > y for x, y in itertools.combinations(perm, 2))
            expected += term * ((-1) ** inversions)
        yield (
            i,
            {},
            args,
            len(args) - 1,
            words(torch.view_as_real(expected)),
            (1,),
            (32,),
        )
    x = torch.randint(-9, 10, (m, m)).double()
    w = torch.randint(-9, 10, (m, m)).double()
    y = torch.ones_like(x)
    args = [
        iv(0),
        iv(0),
        iv(0),
        (words(x),),
        iv(m),
        iv(m),
        iv(m),
        lv(0),
        (words(w),),
        iv(m),
        torch.arange(m, dtype=I),
        m,
        0,
        (words(y),),
        iv(0),
        lv(0),
        iv(m),
        1,
    ]
    yield 187, {}, args, 13, (words(y + x.T @ w),), (1, 1), (16, 16)
