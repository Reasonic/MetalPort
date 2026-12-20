"""Distinguish real-input coverage from forced SM89 device-call diagnostics."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import struct
from unittest.mock import patch

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import sass, use_compiler
from metalport.runtime import Unsupported
from benchmarks.compatibility.fetch import digest
from .binary import PANELS, cases, numerical, prepare, snapshot
from .sm89_boundaries import SCALES, feature
from .sm89_helpers import FIELD_SEED
from .sm89_paths import edge_cases
from .sm89_storage_edges import extra_inputs


def offsets(data):
    """Read the actual CALL.REL continuations before looking at the translation."""
    _, _, code, _, _, bodies = sass._module(data)
    return [
        (pc + 1) * 16
        for pc, (a, _) in enumerate(struct.iter_unpack("<QQ", code))
        if a & 4095 == 0x944 and (pc + 1) * 16 + (a >> 32) in bodies
    ]


def layout(source):
    """Locate the nearest conditional branch over each checked return.

    No runtime code depends on the textual shape of this diagnostic. Require a
    one-to-one mapping to binary CALL sites and independent skip branches.
    """
    lines = source.splitlines()
    targets = {v[:-1]: j for j, v in enumerate(lines) if v.endswith(":")}
    branches = {
        j: targets[v.split()[-1][:-1]]
        for j, v in enumerate(lines)
        if re.fullmatch(r"@!?%p\d+ bra block\d+;", v)
    }
    sites = {}
    for j, v in enumerate(lines):
        if re.fullmatch(r"resume\d+:", v):
            assert lines[j - 3].endswith("bra " + v[:-1] + ";")
            start = max(k for k, t in branches.items() if k < j < t)
            check = re.fullmatch(r"setp.eq.u32 %p\d+, %r\d+, (\d+);", lines[j - 6])
            assert check is not None
            continuation = int(check[1])
            assert continuation % 16 == 0 and continuation not in sites
            sites[continuation] = (start, j - 6)
    assert len({x[0] for x in sites.values()}) == len(sites)
    return sites


def instrument(src, sites, forced, poison=None, *, dynamic=False):
    """Make selected skips false, optionally corrupting one expected return.

    Preserve the register contents, helper body, return instruction and
    original output checks. Use an odd offset or a grid-bounded block index
    to make the expected continuation impossible for this launch.
    """
    lines = src.splitlines()
    temp = max(int(i) for i in re.findall(r"%p(\d+)", src)) + 1
    assert temp < int(re.search(r"%p<(\d+)>", src)[1])
    for k in forced:
        branch = sites[k][0]
        lines[branch] = (
            f"setp.ne.u32 %p{temp}, 0, 0;\n@%p{temp} " + lines[branch].split(" ", 1)[1]
        )
    if poison is not None:
        j = sites[poison][1]
        assert lines[j].endswith(f", {poison};")
        if dynamic:
            # In a nullable specialization LLVM can delete every store
            # after a statically false return check. Compare to a block ID
            # bounded below the real continuation by the chosen grid.
            word = max(int(x) for x in re.findall(r"%r(\d+)", src)) + 1
            assert word < int(re.search(r"%r<(\d+)>", src)[1])
            lines[j] = f"mov.u32 %r{word}, %ctaid.x;\n" + lines[j].replace(
                f", {poison};", f", %r{word};"
            )
        else:
            lines[j] = lines[j].replace(f", {poison};", f", {poison + 1};")
    return "\n".join(lines) + "\n"


def run(path, state, tests, src=None, *, probe=False):
    if src is None:
        op = prepare(path, "sass", state)
    else:
        with patch.object(sass, "translate", return_value=src) as mock:
            op = prepare(path, "sass", state)
            assert mock.call_count == 1
    result = []
    for test in tests:
        try:
            error = numerical.check_launch(op.compiled, op, *test)
        except Unsupported as exc:
            assert probe and "device assertion" in str(exc), str(exc)
            result.append(True)
        else:
            result.append(False if probe else float(error))
    return result


def lrn_gradient(c, window, beta=-0.75):
    gen = torch.Generator().manual_seed(115)
    # Ensure zero and nonzero numerators in every channel.
    image = torch.randn((2, c, 3, 5), generator=gen)
    image[:, :, :, 0] = 0
    grad = torch.randn(image.shape, generator=gen)

    def pool(x):
        return torch.nn.functional.avg_pool3d(
            x, (window, 1, 1), 1, (window // 2, 0, 0), divisor_override=1
        )

    norm = pool(image.square()) * 0.2 + 1
    act = image * norm.pow(beta)
    ref = grad * norm.pow(beta) - 0.3 * image * pool(grad * act / norm)
    return (
        [
            30,
            image,
            act,
            norm,
            grad,
            2,
            c,
            3,
            5,
            window,
            beta,
            0.3,
            torch.zeros_like(image),
        ],
        {12: ref},
        (2,),
        (7,),
    )


def even_median():
    h, w = 21, 6
    vals, loc = torch.randn(h, w, generator=torch.Generator().manual_seed(139)).sort(
        dim=1
    )
    vals[::2] = torch.arange(-5, 6, 2).float()
    k = w // 2 + 1
    indices = loc[:, k - 2 : k]
    ref = vals[:, k - 2 : k].mean(1)
    return (
        [
            vals[:, :k].contiguous(),
            loc[:, :k].contiguous(),
            torch.zeros(h, dtype=torch.int64),
            torch.zeros(h, dtype=torch.int64),
            -10.0,
            torch.zeros(h, 2, dtype=torch.int64),
            torch.zeros(h),
            2.0,
            False,
            h,
            k,
        ],
        {5: indices, 6: ref},
        (1,),
        (3,),
    )


def shape_inputs(tests):
    # Three loop bodies use padding, sequence lengths, or neither. A
    # three-lane grid gives 15 values per lane, covering the tail and
    # every copy of the four-way unrolled loop in the latter two cases.
    for with_lengths in (True, False):
        a, _, _, _ = snapshot(tests["primary"][169][-1])
        a[4] = None
        a[5] = (
            a[6] - torch.arange(a[6], dtype=torch.int32) % 3 if with_lengths else None
        )
        position = a[8] - a[9] + a[5] if with_lengths else a[8]
        expected = a[1][a[3][-1]] * a[12] + a[2][position]
        yield "primary", 169, (a, {0: expected}, (1,), (3,))
    yield "primary", 69, even_median()
    yield "primary", 97, lrn_gradient(17, 9, 0.0)
    for c, w in ((13, 7), (17, 9), (17, 15), (33, 17), (41, 21)):
        yield "primary", 97, lrn_gradient(c, w)
    a, ref, g, b = snapshot(tests["primary"][131][0])
    a[4] = torch.cat([a[4].flatten(), torch.full((113,), 12, dtype=torch.int32)])
    a[1] = a[4].numel()
    ref[4] = torch.cat([ref[4].flatten(), torch.full((113,), -1, dtype=torch.int32)])
    yield "primary", 131, (a, ref, g, b)
    a, ref, g, b = snapshot(tests["primary"][102][0])
    a[2] = None
    ref[0] = a[0].clone()
    ref[0][:, 0] = 0.0
    yield "primary", 102, (a, ref, g, b)
    # Unsigned relative distances. Half the buckets are exact.
    h, w = 2, 37
    lookup = torch.arange(h * 16, dtype=torch.float32).view(h, 16)
    d = (torch.arange(w)[:, None] - torch.arange(w)[None, :]).abs()
    bucket = torch.where(
        d < 8, d, (8 + (d / 8).clamp(min=1).log2() * (8 / 3)).long().clamp(max=15)
    )
    yield (
        "reserve",
        42,
        (
            [torch.zeros(h, w, w), lookup, h, w, 16, False, 64],
            {0: lookup[:, bucket]},
            (h,),
            (32,),
        ),
    )
    h, w = 17, 19
    kh, kw = 9, 9
    g = torch.randn(
        1, 1, h - kh + 1, w - kw + 1, generator=torch.Generator().manual_seed(823)
    )
    result = torch.nn.functional.conv_transpose2d(
        g, torch.ones(1, 1, kh, kw) / (kh * kw)
    )
    yield (
        "reserve",
        149,
        (
            [
                h * w,
                g,
                1,
                1,
                h,
                w,
                h - kh + 1,
                w - kw + 1,
                kh,
                kw,
                1,
                1,
                0,
                0,
                torch.zeros_like(result),
            ],
            {14: result},
            (3,),
            (32,),
        ),
    )
    x = torch.randn((1, 1, 7, 11), generator=torch.Generator().manual_seed(993))
    patches = torch.nn.functional.unfold(x, 3).transpose(1, 2).contiguous()
    yield (
        "reserve",
        93,
        (
            [torch.zeros_like(patches), x, 1, 7, 11, 1, 5, 9, 1, 3, 3, 1, 1, False],
            {0: patches},
            (2,),
            (64,),
        ),
    )

    # A large grid skips the unrolled body of these grid-stride loops.
    # Vary both the remainder and the number of iterations per thread.
    for p, i in (
        ("primary", 78),
        ("primary", 129),
        ("primary", 139),
        ("primary", 169),
        ("reserve", 37),
    ):
        for a, b, _, _ in tests[p][i]:
            for w in (1, 3, 7):
                yield p, i, snapshot((a, b, (1,), (w,)))


def supplements(tests):
    extra = defaultdict(list)
    for p, i, row in shape_inputs(tests):
        extra[p, i].append(row)
    for p, i, row in edge_cases(tests):
        extra[p, i].append(row)
    for p, i, _, batch in extra_inputs(tests):
        extra[p, i].extend(batch)
    for i in (65, 159):
        extra["primary", i].extend(feature(i, 8, scale=s) for s in SCALES)
    # Invalid columns are supposed to produce infinity. This is a semantic
    # branch, so exercise it with the caller's inputs, never by overriding it.
    args, refs, grid, block = snapshot(tests["primary"][194][0])
    args[2][0] = -1
    args[2][-1] = args[1].shape[1]
    refs[0][:, [0, -1]] = float("inf")
    extra["primary", 194].append((args, refs, grid, block))
    return extra


def exercise(path, data, state, ordinary, extra):
    src = sass.translate(data)
    sites = layout(src)
    assert list(sites) == offsets(data)
    batch = ordinary + extra
    dynamic = any(any(arg is None for arg in t[0]) for t in batch)
    if dynamic:
        assert all(t[2][0] <= min(sites) for t in batch)
    checks = run(path, state, batch)
    observed = []
    missing = []
    for k in sites:
        hits = run(
            path,
            state,
            batch,
            instrument(src, sites, [], k, dynamic=dynamic),
            probe=True,
        )
        observed.append(dict(continuation=k, taken=hits))
        if not any(hits):
            missing.append(k)
    control = None
    if missing:
        override = instrument(src, sites, missing)
        errors = run(path, state, batch, override)
        probes = []
        for k in missing:
            hits = run(
                path,
                state,
                batch,
                instrument(src, sites, missing, k, dynamic=dynamic),
                probe=True,
            )
            probes.append(dict(continuation=k, taken=hits))
        control = dict(errors=errors, sites=probes)
    return dict(ordinary=len(ordinary), errors=checks, sites=observed, forced=control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    software = runtime_info(torch)
    torch.set_num_threads(1)
    tests = {p: cases(p, FIELD_SEED) for p in PANELS}
    extra = supplements(tests)
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for p in PANELS:
            for i in sorted(tests[p]):
                path = args.root / p / f"{i}.cubin"
                data = path.read_bytes()
                if not offsets(data):
                    continue
                row = exercise(path, data, state, tests[p][i], extra[p, i])
                row.update(panel=p, id=i, sha256=digest(data))
                rows.append(row)
                observed = sum(any(r["taken"]) for r in row["sites"])
                forced = sum(
                    any(r["taken"]) for r in (row["forced"] or {}).get("sites", [])
                )
                print(p, i, len(row["sites"]), observed, forced, flush=True)
    assert software == runtime_info(torch)
    report = dict(
        software=software, implicit_fallback=False, seed=FIELD_SEED, rows=rows
    )
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
