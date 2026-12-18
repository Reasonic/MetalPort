"""Exercise the three eligible Kaldi definitions left outside both 200-entry panels."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.field.corpus import source
from benchmarks.field.run import compile_entry
from benchmarks.field.verify import entry_name, read
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported


def cases(j):
    h, w = [
        (1, 1),
        (3, 31),
        (45, 32),
        (32, 33),
        (257, 513),
        (2049, 127),
        (5, 4099),
        (511, 1024),
        (7, 1025),
    ][j % 9]
    pitch = w + ((j // 9) % 23)
    dims = torch.tensor([h, w, pitch], dtype=torch.int32)
    # Dyadic values let us require exact equality even with fused multiply-add.
    x = torch.randint(-1000, 1001, (h, pitch)).float() / 256
    v = torch.randint(-1000, 1001, (h,)).float() / 128
    want = x.clone()
    want[:, :w] = v[:, None] * (-0.75) + x[:, :w] * 0.25
    yield [-0.75, v, 0.25, x, dims], 3, want, ((w + 15) // 16, (h + 7) // 8), (16, 8)

    n = h * w
    a, b = 1 + j % 5, 1 + (j // 5) % 4
    source = torch.randint(-10000, 10000, (n, a)).float()
    dest = torch.full((n, b), -1.0)
    expected = dest.clone()
    expected[:, 0] = source[:, 0]
    yield [n, source, a, dest, b], 3, expected, ((n + 127) // 128,), (128,)

    indices = torch.stack((torch.randint(h, (n,)), torch.randint(w, (n,))), 1).int()
    indices[0] = torch.tensor([h - 1, w - 1])
    lookup = x[indices[:, 0], indices[:, 1]]
    yield (
        [x, dims, indices, n, torch.zeros_like(lookup)],
        4,
        lookup,
        ((n + 127) // 128,),
        (128,),
    )


def launch(k, args, slot, expected, grid, block, cupy, negative):
    buffers = [v.to("mps") if torch.is_tensor(v) else v for v in args]
    if negative:
        # Remove the last writable element and any trailing padding.
        if slot == 4:
            keep = expected.numel() - 1
        elif isinstance(args[0], int):
            keep = (args[0] - 1) * args[4]
        else:
            rows, cols, stride = args[4].tolist()
            keep = (rows - 1) * stride + cols - 1
        if keep == 0:
            return False
        trimmed = buffers[slot].flatten()[:keep]
        bound = list(buffers)
        bound[slot] = trimmed
    else:
        bound = buffers
    try:
        if cupy:
            k(
                grid,
                block,
                tuple(cp.asarray(v) if torch.is_tensor(v) else v for v in bound),
            )
        else:
            k.launch(grid, block, bound)
    except Unsupported as exc:
        if not negative or "out of bounds" not in str(exc):
            raise
    else:
        assert not negative
    for i, b in enumerate(buffers):
        if torch.is_tensor(b):
            want = expected if i == slot and not negative else args[i]
            assert torch.equal(b.cpu(), want), (i, slot, grid, block, cupy, negative)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=9)
    p.add_argument("--seed", type=int, default=860000)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    rows = read("selection")["eligible_remainder"]
    assert [r["name"] for r in rows] == [
        "_add_vec_to_cols",
        "_cublas_copy_kaldi",
        "_matrix_lookup",
    ]
    passed, guards = Counter(), Counter()
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        direct = [compile_entry(row) for row in rows]
        modules = [
            cp.RawModule(
                code=source(r), name_expressions=(entry_name(r),)
            ).get_function(entry_name(r))
            for r in rows
        ]
        for j in range(a.count):
            torch.manual_seed(a.seed + j)
            for i, args in enumerate(cases(j)):
                for cupy, k in ((False, direct[i]), (True, modules[i])):
                    key = ("cupy/" if cupy else "direct/") + rows[i]["name"]
                    start = state.counts["compiler/llvm_metal"]
                    assert launch(k, *args, cupy, False)
                    if cupy:
                        assert state.counts["compiler/llvm_metal"] == start + 1
                    passed[key] += 1
                    if j % 9 != 0 and j % 4 == 1 and launch(k, *args, cupy, True):
                        guards[key] += 1
            if j % 50 == 0:
                print(j + 1, passed.total(), guards.total(), flush=True)
    assert info == runtime_info(torch)
    assert set(passed.values()) == {a.count} and len(passed) == 6
    data = dict(
        software=info,
        implicit_fallback=False,
        programs=[r["program"] for r in rows],
        count=a.count,
        seed=a.seed,
        passed=passed,
        guards=guards,
    )
    a.output.write_text(json.dumps(data, indent=2) + "\n")
    print(passed.total(), guards.total())


if __name__ == "__main__":
    main()
