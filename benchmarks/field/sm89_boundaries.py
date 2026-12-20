"""Shape, precision and negative controls for the six remaining SM89 field images."""

import argparse
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import torch

import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import sass, use_compiler
from metalport.runtime import Unsupported
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, SM89_FINAL, launch, prepare
from .sm89_paths import reach

COUNTS = (
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    15,
    16,
    17,
    20,
    23,
    24,
    31,
    32,
    33,
    47,
    48,
    49,
    63,
    64,
)


def feature(i, n, batches=1, seed=652314, scale=None):
    # Four full pillars per block. Nontrivial origins and anisotropic spacing.
    rng = torch.Generator().manual_seed(seed)
    width = 4 if i == 65 else 5
    size = batches * 4
    coords = torch.randint(0, 10, (size, 4), dtype=torch.int32, generator=rng)
    points = torch.randn((size, n, width), generator=rng)
    if scale is not None:
        points[:, :, :3].fill_(scale)
    count = torch.tensor(
        [1, max(1, n // 2), n, max(1, n - 1)] * batches, dtype=torch.int32
    )
    active = torch.full((batches,), 4, dtype=torch.int32)
    cell = torch.tensor([0.125, 0.5, 1.5])
    offset = torch.tensor([-1.0, 1.25, -2.5])
    dest = torch.full((size, n, 10), -7.0)
    expected = torch.zeros_like(dest)
    for j, num in enumerate(count.tolist()):
        row = points[j, :num]
        xyz = row[:, :3]
        center = (coords[j, [3, 2, 1]].float() + 0.5) * cell + offset
        expected[j, :num] = torch.cat([row, xyz - xyz.mean(0), xyz - center], dim=1)[
            :, :10
        ]
    return (
        [
            batches,
            4,
            points,
            count,
            coords,
            active,
            *cell.tolist(),
            *offset.tolist(),
            10,
            n,
            4,
            dest,
        ],
        {5: active, 15: expected},
        (batches,),
        (4 * n,),
    )


def stack(cols, widths, seed=652314):
    rng = torch.Generator().manual_seed(seed)
    rows = sum(widths)
    starts = torch.tensor([0, *widths], dtype=torch.int64).cumsum(0)
    args = tuple(torch.randn((cols, w), generator=rng) for w in widths)
    n = cols * rows
    return (
        [torch.zeros(cols, rows), args, starts, len(args), n, rows, cols],
        {0: torch.cat(args, dim=1)},
        ((n + 63) // 64,),
        (64,),
    )


def lrn(channels, window, seed=106112):
    x = torch.randn((2, channels, 3, 5), generator=torch.Generator().manual_seed(seed))
    y = torch.empty_like(x)
    before = (window - 1) // 2
    after = window - 1 - before
    for j in range(channels):
        y[:, j] = 1.125 + 0.125 * x[:, max(0, j - before) : j + after + 1].square().sum(
            1
        )
    return (
        [30, x, 2, channels, 3, 5, window, 0.125, 1.125, torch.full_like(x, -1.0)],
        {9: y},
        (2,),
        (7,),
    )


def pool(w, h, c=3, seed=716118):
    rng = torch.Generator().manual_seed(seed)
    # Views split non-overlapping windows. Integer values force tied maxima.
    b, oh, ow = 2, 2, 3
    x = torch.randint(0, 9, (b, oh * h, ow * w, c), generator=rng).float()
    d = torch.randn((b, oh, ow, c), generator=rng)
    original = torch.randn(x.shape, generator=rng)
    windows = x.view(b, oh, h, ow, w, c)
    output = windows.amax((2, 4), keepdim=True)
    adds = torch.where(windows == output, d[:, :, None, :, None, :], 0.0)
    y = original + adds.reshape_as(x)
    return (
        [
            original,
            d,
            x,
            output.view_as(d),
            b,
            c,
            ow * w,
            oh * h,
            ow * w * oh * h * c,
            ow,
            oh,
            ow * oh * c,
            w,
            h,
            w,
            h,
        ],
        {0: y},
        ((d.numel() + 31) // 32,),
        (32,),
    )


def embed(steps, width, period=10000, pad=0, *, reduced=False):
    steps = torch.as_tensor(steps, dtype=torch.float32)
    out = torch.full((steps.numel(), width + pad), -11.0)
    ref = out.clone()
    half = width // 2
    j = torch.arange(half, dtype=torch.float32)
    x = -torch.tensor(period, dtype=torch.float32).log() * j / half
    freq = instruction_freq(x) if reduced else x.exp()
    angles = steps[:, None] * freq[None, :]
    ref[:, :half] = angles.cos()
    ref[:, half : half * 2] = angles.sin()
    if width % 2:
        ref[:, width - 1] = 0.0
    return (
        [steps, out, 4 * (width + pad), width, period],
        {1: ref},
        ((half + (width % 2) + 15) // 16, steps.numel()),
        (16,),
    )


def instruction_freq(x):
    """Independent CPU check of the image's two rounded FFMA steps before EX2.

    This supplements the public PyTorch reference. The two references can
    differ even when the EX2 operation itself rounds to the nearest float.
    """
    k = struct.unpack("<f", struct.pack("<I", 0x3BBB989D))[0]
    power = (
        torch.floor((x.double() * k + 0.5).float().clamp(0, 1).double() * 252) - 126.0
    )
    part = (x.double() * 1.4426950216293334961 - power).float()
    z = (x.double() * 1.925963033500011079e-08 + part.double()).float()
    return z.double().exp2().float() * torch.exp2(power.float())


WIDTHS = (2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 128, 512, 513, 768, 1024, 2048, 4096)
STEPS = (0.0, 0.2, -0.5, 1.5, 3.0, 16.0, 32.0, 250.0, 999.0)
SCALES = (0.0, 2.0**-127, 2.0**119)


def shapes(i):
    if i == 63:
        for n in (1, 7, 15):
            for w in ((2,), (1, 7), (5, 1, 13, 2), (1,) * 10, (3, 7, 15, 31, 13)):
                yield stack(n, w)
    elif i in (65, 159):
        for n in COUNTS:
            for b in (1, 2):
                yield feature(i, n, b)
    elif i == 162:
        for n in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 127):
            for w in (1, 2, 3, 5, 8, 9, 13, 17, 31):
                if w <= n * 2:
                    yield lrn(n, w)
    elif i == 165:
        for w in (1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 20, 24, 31, 32, 33):
            for h in (1, 2, 3, 5):
                yield pool(w, h)
    else:
        assert i == 55
        for w in WIDTHS:
            yield embed(STEPS[:-1], w, pad=3)
        # Unit frequency isolates sine/cosine reduction from frequency error.
        for power in (
            10,
            16,
            17,
            21,
            27,
            29,
            31,
            32,
            33,
            43,
            54,
            63,
            64,
            65,
            78,
            91,
            96,
            97,
            101,
            112,
            115,
            125,
            127,
        ):
            angles = torch.linspace(1.0, 1.9, 32) * (2.0**power)
            yield embed(torch.cat([angles, -angles]), 2)
        limit = torch.finfo(torch.float32).max
        yield embed([105614.0, 105615.0, 105616.0, -105615.0, limit, -limit], 2)


def precision(op, state):
    rows = []
    for w in WIDTHS:
        a, ref, g, b = embed(STEPS, w, pad=3)
        _, target, _, _ = embed(STEPS, w, pad=3, reduced=True)
        before = state.counts["compiler/llvm_metal"]
        x, y = a[0].to("mps"), a[1].to("mps")
        op(g, b, (cp.asarray(x), cp.asarray(y), *a[2:]))
        assert state.counts["compiler/llvm_metal"] == before + 1
        assert torch.equal(x.cpu(), a[0])
        result = y.cpu()
        assert torch.equal(result[:, w:], a[1][:, w:])
        torch.testing.assert_close(result, target[1], rtol=3e-5, atol=3e-5)
        diff = (result - ref[1]).abs()
        different = ~torch.isclose(result, ref[1], rtol=3e-5, atol=3e-5)
        assert not different[:-1].any()
        rows.append(
            dict(
                width=w,
                max_abs=float(diff.max()),
                outside=int(different.sum()),
                reduced_max_abs=float((result - target[1]).abs().max()),
            )
        )
    return rows


def patch(data, at, fmt, value):
    raw = bytearray(data)
    struct.pack_into(fmt, raw, at, value)
    return bytes(raw)


def flip(data, pc, mask, second=False):
    headers, _, _, text, *_ = sass._sections(data)
    at = headers[text][4] + pc * 16 + 8 * second
    return patch(data, at, "<Q", struct.unpack_from("<Q", data, at)[0] ^ mask)


def malformed(images):
    raw = images[55]
    hs, parts, _, text, *_ = sass._sections(raw)
    slot = hs[text][7] & 0xFFFFFF
    offsets = {
        kind: hs[5][4] + 12 * j + 8
        for j, (kind, symbol, _) in enumerate(struct.iter_unpack("<III", parts[5]))
        if slot == symbol
    }
    for n in (0, 7, 4100):
        damaged = raw
        for kind in (0x81104, 0x81204):
            damaged = patch(damaged, offsets[kind], "<I", n)
        yield f"frame size {n}", damaged
    yield "inconsistent frame", patch(raw, offsets[0x81104], "<I", 16)
    for name, i, pc, mask, second in (
        ("bad constant slot", 55, 97, 512 << 32, False),
        ("unaligned private read", 55, 121, 1 << 40, False),
        ("private store encoding", 55, 112, 1 << 16, False),
        ("CAS mode", 65, 84, 256, True),
        ("saved carry", 165, 137, 1 << 23, True),
        ("different parameter", 165, 151, 512 << 32, False),
        ("predicated high", 162, 107, 1 << 12, False),
        ("predicated low", 162, 106, 1 << 12, False),
        ("predicate carry", 162, 107, 1 << 23, True),
        ("table low shift", 63, 58, 2048, True),
        ("table high shift", 63, 60, 2048, True),
        ("table carry", 63, 60, 1 << 23, True),
        ("table high register", 63, 60, 1 << 32, False),
    ):
        yield name, flip(images[i], pc, mask, second)


def rollback(op, t, error):
    originals = []

    def move(x):
        if type(x) is tuple:
            return tuple(map(move, x))
        if torch.is_tensor(x):
            value = x.to("mps")
            originals.append((x, value))
            return cp.asarray(value)
        return x

    args, _, grid, block = t
    buffers = tuple(map(move, args))
    try:
        op(grid, block, buffers)
    except Unsupported as exc:
        assert error in str(exc), str(exc)
    else:
        raise AssertionError("accepted an invalid launch")
    assert all(torch.equal(src, dst.cpu()) for src, dst in originals)


def faults(images, state):
    rejected = []
    for name, raw in malformed(images):
        try:
            sass.translate(raw)
        except Unsupported:
            rejected.append(name)
        else:
            raise AssertionError(name)
    rolled = []
    with TemporaryDirectory() as path:
        for name, i, pc, mask, t, error in (
            (
                "different shared cell",
                65,
                82,
                4 << 40,
                feature(65, 16),
                "shared-memory hazard",
            ),
            ("different low word", 165, 147, 12 << 32, pool(17, 3), "device assertion"),
            (
                "private offset",
                55,
                123,
                0x40 << 40,
                embed([1.0, 2.0**36], 2),
                "out of bounds",
            ),
        ):
            file = Path(path) / f"{i}.cubin"
            file.write_bytes(flip(images[i], pc, mask))
            rollback(prepare(file, "sass", state), t, error)
            rolled.append([name, error])
    return dict(rejected=rejected, rollback=rolled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    software = runtime_info(torch)
    rows = []
    images = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for p, ids in SM89_FINAL.items():
            for i in sorted(ids):
                images[i] = (args.root / p / f"{i}.cubin").read_bytes()
                for layout in FORMATS if i == 55 else FORMATS[3:]:
                    file = args.root / p / f"{i}.{layout}"
                    op = prepare(
                        file, "sass" if layout in FORMATS[3:] else "fatbin_ptx", state
                    )
                    row = dict(
                        panel=p, id=i, layout=layout, sha256=digest(file.read_bytes())
                    )
                    row["shapes"] = launch(op, state, p, i, list(shapes(i)))
                    if i == 55:
                        row["precision"] = precision(op, state)
                    if i in (65, 159):
                        tests = [feature(i, 8, scale=scale) for scale in SCALES]
                        row["extremes"] = launch(op, state, p, i, tests)
                        row["sites"] = [reach(file, j, state, tests) for j in range(3)]
                    if i == 63:
                        t = stack(3, (3, 7))
                        t[0][1] = tuple(x[:1] for x in t[0][1])
                        rollback(op, t, "out of bounds")
                        row["short_member"] = True
                    rows.append(row)
                    print(p, i, layout, row["shapes"], flush=True)
        negative = faults(images, state)
    assert software == runtime_info(torch)
    report = dict(software=software, implicit_fallback=False, rows=rows, **negative)
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
