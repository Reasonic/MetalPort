"""Independent CPU references for reviewed launch contracts in the source corpus."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from benchmarks.cupy.run import LOCK, cases, reason, source
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def recipes(n):
    I = torch.int32
    U = torch.uint8
    rand = torch.randn

    def ids(k, *shape):
        return torch.randint(k, shape, dtype=I)

    t = 7
    seq = ids(t + 1, n)
    yield (
        15,
        [
            seq,
            torch.zeros(t, n, dtype=torch.bool),
            torch.tensor(t, dtype=I),
            torch.tensor(n, dtype=I),
        ],
        1,
        torch.arange(t)[:, None] < seq,
    )
    count = ids(3, n)
    rank = ids(4, n) - 1
    mask = (rank == -1) & (count == 0)
    yield (
        19,
        [count, rank, torch.zeros_like(rank), n, 5],
        (1, 2),
        (torch.where(mask, 5, rank), mask.int()),
    )
    k = ids(4, n).long()
    present = torch.tensor([0, 2, 3])
    bins = 5
    target = [
        next((j for j in range(n * i // bins, n * (i + 1) // bins) if k[j] == kind), -1)
        for kind in present
        for i in range(bins)
    ]
    yield (
        40,
        [k, n, present, 3, bins, torch.zeros(15, dtype=torch.int64)],
        5,
        torch.tensor(target),
    )
    for case in (48, 198):
        data = rand(n, 9)
        expected = data.clone()
        expected[:, 5:] = data[:, 4:5] if case == 48 else data[:, :4].flip(1)
        yield (
            case,
            [data, 2, torch.tensor([n, 9]), torch.tensor([36, 4]), 1, 4, 0],
            0,
            expected,
        )
    idx = ids(7, n)
    yield (
        58,
        [idx, torch.ones(7, dtype=I), n],
        1,
        1 + torch.bincount(idx, minlength=7).int(),
    )
    w = rand(4, n)
    ix = ids(13, 4, n)
    x = rand(13, 5)
    yield (
        109,
        [w, ix, x, torch.zeros(5, n), n, 4, 5],
        3,
        (w[:, :, None] * x[ix.long()]).sum(0).T,
    )
    imgs = rand(9, n)
    bins = ids(4, 9)
    ok = ids(2, 9).byte()
    out = rand(4, n)
    yield (
        111,
        [imgs, bins, ok, out, n, 9],
        3,
        out.index_add(0, bins.long(), imgs * ok[:, None]),
    )
    ar = torch.ones(n, n, dtype=torch.bool)
    expected = torch.zeros_like(ar)
    expected[2:-2, 2:-2] = True
    yield 135, [ar, 2, n, n, n * n], 0, expected
    x = rand(n)
    yield 140, [x], 0, x.half().float()
    z = ids(2**28, n).long() * 2**32 + ids(2**24, n).long()
    yield (
        144,
        [z, torch.zeros_like(z), n],
        1,
        torch.tensor([int(v).bit_count() for v in z]),
    )
    yield 151, [x], 0, 2 * x
    packed = ids(256, 5, (n + 3) // 4).byte()
    mat = (
        torch.stack([(packed >> shift) & 3 for shift in (6, 4, 2, 0)], -1)
        .flatten(1)[:, :n]
        .float()
    )
    yield (
        190,
        [packed, torch.zeros(5, n), n, 5, packed.size(1)],
        1,
        mat.masked_fill(mat == 3, 0),
    )
    seeds = ids(2**30, n)
    bits = []
    for seed in seeds.tolist():
        a = [1] + [0] * 30
        b = [(seed >> i) & 1 for i in range(31)]
        for i in range(1641):
            a.append(a[i] ^ a[i + 3])
            b.append(b[i] ^ b[i + 1] ^ b[i + 2] ^ b[i + 3])
        bits.append([a[j] ^ b[j] for j in range(1604, 1641)])
    yield (
        157,
        [seeds, torch.empty(n, 37, dtype=U), n, 37, 4],
        1,
        torch.tensor(bits, dtype=U),
    )

    col = ids(n, n, 3)
    yield (
        3,
        [z, col, torch.arange(n + 1, dtype=I) * 3, torch.zeros_like(z), n],
        3,
        z[col[:, 0]] ^ z[col[:, 1]] ^ z[col[:, 2]],
    )
    yield 90, [x, torch.zeros_like(x), n], 1, 2 * x
    a, b = rand(n, 2), rand(n, 2)
    prod = torch.view_as_real(torch.view_as_complex(a) * torch.view_as_complex(b))
    yield 139, [a, b, torch.zeros_like(a), n], 2, prod
    # Include both escaping and bounded trajectories away from the boundary.
    c = torch.tensor([[0.0, 0.0], [-1.0, 0.0], [3.0, 0.0], [1.0, 1.0], [0.0, 0.25]])[
        torch.arange(n) % 5
    ]
    expected = torch.tensor([255, 255, 0, 1, 255], dtype=U)[torch.arange(n) % 5]
    yield 143, [c, torch.zeros(n, dtype=U)], 1, expected
    length = 1 << n.bit_length()
    arr = ids(300, length)
    pair = arr.reshape(-1, 2).sort(1).values
    pair[1::2] = pair[1::2].flip(1)
    yield 196, [arr, length, 1, 2], 0, pair.flatten()
    cc = rand(n, 32)
    yield 199, [cc, torch.zeros(n, 9), n, 32, 4], 1, cc[:, torch.arange(-4, 5)]

    # One block per channel keeps the FIR halo inside that channel.
    signal = rand(2, n, 2)
    taps = rand(5)
    reference = torch.nn.functional.conv1d(
        signal.permute(0, 2, 1), taps.flip(0).repeat(2, 1, 1), padding=2, groups=2
    ).transpose(1, 2)
    yield 61, [torch.zeros_like(signal), signal, n, 2 * n, taps, 5], 0, reference


def replay(case, inputs, outputs, expected, n, state):
    c = cases()[case]
    op = cp.RawKernel(source(c), c["name"])
    if type(outputs) is int:
        outputs, expected = (outputs,), (expected,)
    ref = dict(zip(outputs, expected, strict=True))
    device = [a.contiguous().to("mps") if torch.is_tensor(a) else a for a in inputs]
    args = tuple(cp.asarray(a) if torch.is_tensor(a) else a for a in device)
    work = ref[outputs[0]].numel() if case in (48, 198, 135, 190, 196, 199) else n
    grid, block = (
        (((work + 63) // 64,), (64,)) if case not in (140, 151, 143) else ((1,), (n,))
    )
    before = state.counts["compiler/llvm_metal"]
    if case == 61:
        op((2,), (n,), args, shared_mem=(n + 5) * 8 + 5 * 4)
    else:
        op(grid, block, args, shared_mem=256 if case == 90 else 0)
    assert state.counts["compiler/llvm_metal"] == before + 1
    error = 0.0
    for i, v in enumerate(device):
        if torch.is_tensor(v):
            gold = ref.get(i, inputs[i])
            out = v.cpu()
            tol = 3e-5 if out.is_floating_point() and i in ref else 0.0
            torch.testing.assert_close(out, gold, rtol=tol, atol=tol)
            if tol:
                error = max(error, float((out - gold).abs().max()))
    return error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        parser.error("Requires MPS, assertions and fallback disabled")
    data = dict(
        software=runtime_info(torch), manifest=LOCK, implicit_fallback=False, rows=[]
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for n in (17, 131):
            torch.manual_seed(234000 + n)
            for i, inputs, out, gold in recipes(n):
                try:
                    error = replay(i, inputs, out, gold, n, state)
                    row = dict(passed=True, error=error)
                except Exception as exc:
                    row = dict(passed=False, reason=reason(exc))
                    print(n, i, repr(str(exc)[:135]))
                data["rows"].append(dict(id=i, n=n, **row))
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(sum(r["passed"] for r in data["rows"]), len(data["rows"]))
