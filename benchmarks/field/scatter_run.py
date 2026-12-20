"""Exercise upstream Triton atomics on MPS, including the returned old values."""

import argparse
from collections import Counter
import hashlib
import json
import operator
import os
from pathlib import Path
import random

import torch

from metalport.benchmark import runtime_info
from metalport.compiler.session import TritonKernel
from metalport.runtime import Unsupported

DTYPES = {"i32": torch.int32, "i64": torch.int64, "fp32": torch.float32}
METHODS = [operator.add, operator.or_, operator.and_, operator.xor, min, max]
BLOCKS = {32: 1, 128: 2, 512: 4}


def cases():
    for name, counts in (("scatter", (6, 4, 1)), ("observe", (2, 1, 1))):
        for dtype, count in zip(DTYPES, counts, strict=True):
            for op in range(count):
                for block in BLOCKS:
                    yield name, dtype, op, block


def reject(fn):
    try:
        fn()
    except Unsupported:
        return
    raise AssertionError("Accepted an unsupported operation")


def returned(values, cells, n, banks, exchange, step):
    for bank, last in enumerate(cells):
        prior = values[bank:n:banks]
        if exchange:
            # Each input writes a unique, nonzero ID. Walking predecessors
            # from the last value must visit every ID exactly once.
            unseen = set(range(bank + 1, n + 1, banks))
            while last:
                unseen.remove(last)
                last = values[last - 1]
            assert not unseen
        else:
            assert last == step * len(prior)
            assert sorted(prior) == [step * i for i in range(len(prior))]


def exercise(path, case, repeat, seed):
    name, kind, op, block = case
    raw = path.read_bytes()
    blob = json.loads(raw)
    digest = hashlib.sha256(
        (Path(__file__).parent / "scatter" / "atomics.py").read_bytes()
    )
    assert blob["digest"] == digest.hexdigest() and blob["version"] == "3.5.1"
    assert blob["name"] == name and blob["args"][0][1] == "*" + kind
    assert (
        blob["constants"] == {"BLOCK": block, "OP": op}
        and blob["warps"] == BLOCKS[block]
    )
    kernel = TritonKernel(blob)
    observed = name == "observe"
    assert kernel.kernel.ordered_grid is (observed and kind == "i64")
    counts = Counter()
    for invalid in ("global.gpu.acq_rel.", "global.sys.relaxed."):
        changed = blob["llvm"].replace("global.gpu.relaxed.", invalid)
        assert changed != blob["llvm"]
        reject(lambda: TritonKernel(dict(blob, llvm=changed)))
        counts["invalid_order_or_scope"] += 1
    rng = random.Random(seed)
    dtype = DTYPES[kind]
    for j in range(repeat):
        n = rng.randint(2, block * 5)
        banks = rng.choice((1, 3, 8, 17, 63))
        shape = ((n + block - 1) // block,)
        step = 2**42 + 23 if kind == "i64" else 1
        if observed:
            host = list(range(1, n + 1)) if op else [step] * n
            initial = [0] * banks
        elif kind == "fp32":
            # Dyadic summands keep even the worst-case sum exactly representable.
            host = [rng.randint(-512, 512) / 32 for _ in range(n)]
            initial = [1.25] * banks
        else:
            bits = 64 if kind == "i64" else 32

            def random_value():
                if op in (1, 2) and j % 2:
                    x = 1 << rng.randrange(bits - 1)
                    return ~x if op == 2 else x
                return rng.getrandbits(bits) - (1 << (bits - 1))

            host = [random_value() for _ in range(n)]
            initial = [random_value() for _ in range(banks)]
        src = torch.tensor(host, dtype=dtype, device="mps")
        dst = torch.tensor(initial, dtype=dtype, device="mps")
        prior = [torch.full_like(src, -17)] if observed else []
        launch = kernel[shape]
        args = src, dst, *prior
        launch(*args, n, banks, block, op)
        if observed:
            returned(prior[0].tolist(), dst.tolist(), n, banks, op, step)
            counts["returned"] += n
        else:
            ref = list(initial)
            for i, value in enumerate(host):
                bank = i % banks
                x = METHODS[op](ref[bank], value)
                if kind != "fp32":
                    half = 1 << (bits - 1)
                    x = (x + half) % (2 * half) - half
                ref[bank] = x
            assert dst.tolist() == ref, (case, j)
        assert src.tolist() == host
        counts["valid"] += 1
        counts["updates"] += n
        # Invalid source and destination each leave *all* staged outputs intact.
        for pos in range(2 + int(observed)):
            before = [x.clone() for x in args]
            bad = list(args)
            bad[pos] = bad[pos][:-1] if pos != 1 else bad[pos][: min(n, banks) - 1]
            reject(lambda: launch(*bad, n, banks, block, op))
            assert all(torch.equal(x, y) for x, y in zip(before, args, strict=True))
            counts["rollback"] += 1
    return dict(
        case=path.stem,
        sha256=hashlib.sha256(raw).hexdigest(),
        ordered=kernel.kernel.ordered_grid,
        counts=counts,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeat", type=int, default=128)
    p.add_argument("--seed", type=int, default=700813)
    args = p.parse_args()
    if not (
        __debug__
        and torch.backends.mps.is_available()
        and args.repeat > 0
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    ):
        p.error("Use MPS, assertions, positive repeats and disabled fallback")
    torch.set_num_threads(1)
    results = []
    for case in cases():
        name = "-".join(map(str, case))
        row = exercise(args.root / (name + ".json"), case, args.repeat, args.seed)
        print(name, row["counts"], flush=True)
        results.append(row)
    data = dict(
        software=runtime_info(torch),
        implicit_fallback=False,
        repeat=args.repeat,
        seed=args.seed,
        rows=results,
    )
    with args.output.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
