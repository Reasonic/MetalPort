"""Build PTX fixtures and check 64-bit integer updates from machine-only images."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import struct

import torch

import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import fatbin, use_compiler
from metalport.runtime import Unsupported
from .wide_reductions import OPS, ptx, signed

TARGETS = (70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 120)
METHODS = dict(OPS, min=min, max=max, exch=lambda a, b: b)


def sources():
    for arch in TARGETS:
        for op in METHODS:
            for observed in (True, False):
                if not observed and op == "exch":
                    continue
                text = ptx(op, observed).replace("sm_89", f"sm_{arch}")
                if arch >= 100:
                    text = text.replace("8.5", "8.7")
                text = text.replace("min.b64", "min.u64").replace("max.b64", "max.u64")
                text = text.replace(".param .u32 banks", ".param .u64 old").replace(
                    "ld.param.u32 %r1, [banks];", "ld.param.u64 %rd11, [old];"
                )
                text = text.replace("rem.u32 %r7, %r6, %r1;", "and.b32 %r7, %r6, 3;")
                if observed:
                    text = text.replace(
                        "ret;",
                        "add.s64 %rd5, %rd11, %rd6;\nst.global.u64 [%rd5],%rd10;\nret;",
                    )
                else:
                    text = text.replace(", .param .u64 old", "").replace(
                        "ld.param.u64 %rd11, [old];", ""
                    )
                yield arch, op, "atom" if observed else "red", text


def check_files(base, arch, source):
    elf = base.with_suffix(".cubin").read_bytes()
    packed = base.with_suffix(".fatbin").read_bytes()
    assert base.with_suffix(".ptx").read_text() == source
    flags = struct.unpack_from("<I", elf, 48)[0]
    if arch >= 100:
        from metalport.compiler import sass_blackwell

        assert elf.startswith(sass_blackwell.IDENT) and sass_blackwell.profile(
            arch, flags
        )
    else:
        assert flags == arch * 0x10001 | 0x500
    assert fatbin.unpack(packed, 131072) == ("cubin", elf)
    return {
        k: hashlib.sha256(data).hexdigest()
        for k, data in (("ptx", source.encode()), ("cubin", elf), ("fatbin", packed))
    }


def exercise(path, op, observed, seed, repeat):
    module = cp.RawModule(path=str(path))
    module.compile()
    kernel = module.get_function("reduce64")
    rng = random.Random(seed)
    counts = Counter()
    update = METHODS[op]
    for j in range(repeat):
        blocks = 1 + (j % 5)
        lanes = (1, 17, 32, 64, 128)[(j // 5) % 5]
        n = blocks * lanes
        host = [signed(rng.getrandbits(64)) for _ in range(n)]
        initial = (
            [-1, -(1 << 63), 0, 2**32 - 1]
            if j % 2 == 0
            else [signed(rng.getrandbits(64)) for _ in range(4)]
        )
        ref = initial.copy()
        old = []
        for i, x in enumerate(host):
            k = i % 4
            old.append(ref[k])
            ref[k] = signed(update(ref[k] % 2**64, x % 2**64))
        values = torch.tensor(host, device="mps", dtype=torch.int64)
        dst = torch.tensor(initial, device="mps", dtype=torch.int64)
        args = [dst, values]
        if observed:
            args.append(torch.full_like(values, 17))

        def launch(buffers):
            kernel((blocks,), (lanes,), tuple(cp.asarray(x) for x in buffers))

        launch(args)
        assert dst.tolist() == ref and values.tolist() == host, (path, j)
        if observed:
            # The bounded grid defines x-first order for returned words.
            assert args[2].tolist() == old, (path, j)
            counts["returned"] += n
        counts["updates"] += n
        counts["valid"] += 1
        if n > 1 and j % 8 == 1:
            dst.fill_(53)
            if observed:
                args[-1].fill_(37)
            snapshot = [x.clone() for x in args]
            try:
                launch([*args[:-1], args[-1][:-1]])
            except Unsupported:
                assert all(
                    torch.equal(x, y) for x, y in zip(args, snapshot, strict=True)
                )
            else:
                raise AssertionError((path, j, "missed bad bound"))
            counts["rollback"] += 1
    return counts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--sources", action="store_true")
    option.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=1007157)
    parser.add_argument("--repeat", type=int, default=128)
    args = parser.parse_args()
    if args.sources:
        for arch, op, kind, source in sources():
            folder = args.root / str(arch)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"{op}-{kind}.ptx").open("x") as f:
                f.write(source)
        return
    if not (
        __debug__
        and args.repeat > 0
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    ):
        parser.error("Use MPS with fallback off, positive repeats, assertions on")
    torch.set_num_threads(1)
    rows = []
    with use_compiler(), metalport.enable("mps"):
        for arch, op, kind, source in sources():
            base = args.root / str(arch) / f"{op}-{kind}"
            checksums = check_files(base, arch, source)
            result = {}
            for layout in ("cubin", "fatbin"):
                result[layout] = exercise(
                    base.with_suffix("." + layout),
                    op,
                    kind == "atom",
                    args.seed,
                    args.repeat,
                )
            assert result["cubin"] == result["fatbin"]
            rows.append(
                dict(arch=arch, op=op, kind=kind, sha256=checksums, counts=result)
            )
            print(arch, op, kind, result["cubin"], flush=True)
    report = dict(
        software=runtime_info(torch),
        implicit_fallback=False,
        seed=args.seed,
        repeat=args.repeat,
        rows=rows,
    )
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
