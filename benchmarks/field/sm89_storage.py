"""Replay new machine translations and audit storage and call boundaries."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import struct

import torch
import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import sass, use_compiler
from metalport.runtime import Unsupported
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, PANELS, SM89_STORAGE, cases, prepare
from .sm89_helpers import FIELD_SEED
from .sm89_paths import reach
from .sm89_replay import inventory, run_panel
from .verify_sm89_helpers import REPORTS as BASE
from .verify_sm89_gaps import entries

SEED = 725110
PAIRS = 192


def corruptions(data):
    """Mutate the container and ABI, preserving unrelated offsets."""
    headers, parts, _, text, _, literals, shared, relocated = sass._sections(data)
    sh = sass._ELF.unpack_from(data)[6]

    def change(offset, fmt, value):
        damaged = bytearray(data)
        struct.pack_into(fmt, damaged, offset, value)
        return bytes(damaged)

    if shared:
        yield "oversized shared", change(sh + (text + 1) * 64 + 32, "<Q", 32769)
        yield "wrong shared owner", change(sh + (text + 1) * 64 + 44, "<I", 0)
    if literals:
        yield "overlapping literal bank", change(sh + (text - 2) * 64 + 24, "<Q", 0)
    if relocated:
        yield "unknown relocation", change(headers[9][4] + 8, "<I", 0xFFFFFFFF)
    # An assertion target is only usable with the exact return ABI.
    for j, (w, _) in enumerate(struct.iter_unpack("<QQ", parts[text])):
        if w & 4095 == 0x343:
            at = headers[text][4] + 16 * j
            yield "invalid assertion continuation", change(at - 7 * 16 + 4, "<I", 1)
            yield "invalid assertion target", change(at, "<Q", w ^ (1 << 24))


def negatives(root, panel, i, tests, state):
    for suffix in FORMATS[3:]:
        op = prepare(root / panel / f"{i}.{suffix}", "sass", state)
        args, _, grid, block, *extra = tests[0]
        if i == 6:
            invalid = [("short shared", block, extra[0] // 2, "out of bounds")]
        elif i == 100:
            # tmp is a thread-local scalar written only by lane zero.
            invalid = [("uninitialized lane", (2,), 0, "device assertion")]
        else:
            assert i == 160
            invalid = [
                ("block y", (block[0], 2, 1), 0, "device assertion"),
                ("block z", (block[0], 1, 2), 0, "device assertion"),
            ]
        for label, bad, size, error in invalid:
            xs = [x.to("mps") if torch.is_tensor(x) else x for x in args]
            raw = tuple(cp.asarray(x) if torch.is_tensor(x) else x for x in xs)
            try:
                op(grid, bad, raw, shared_mem=size)
            except Unsupported as exc:
                assert error in str(exc), str(exc)
            else:
                raise AssertionError(label)
            for before, x in zip(args, xs):
                if torch.is_tensor(x):
                    assert torch.equal(x.cpu(), before), label
            yield [i, suffix, label, error]


def controls(root, old, state):
    tests = {panel: cases(panel, FIELD_SEED) for panel in PANELS}
    manifest = []
    rejected = Counter()
    probes = []
    rollback = []
    for (panel, i), status, bodies, calls in inventory(root, old, old):
        assert status != "loader"
        path = root / panel / f"{i}.cubin"
        data = path.read_bytes()
        for name, raw in corruptions(data):
            try:
                sass._module(raw)
            except Unsupported:
                rejected[name] += 1
            else:
                raise AssertionError((panel, i, name))
        if i in SM89_STORAGE[panel]:
            assert status == "translation"
            status = "pass"
            for suffix in FORMATS[3:]:
                assert (
                    digest((root / panel / f"{i}.{suffix}").read_bytes())
                    == old[panel, i]["sha256"][suffix]
                )
            if bodies:
                assert calls >= bodies
                sites = [reach(path, j, state, tests[panel][i]) for j in range(calls)]
                probes.append(dict(panel=panel, id=i, sites=sites))
                print(panel, i, calls, sum(any(s["taken"]) for s in sites), flush=True)
            if panel == "primary" and i in (6, 160):
                rollback.extend(negatives(root, panel, i, tests[panel][i], state))
        manifest.append([panel, i, status, bodies, calls])
    return dict(
        inventory=manifest, corruptions=dict(rejected), rollback=rollback, probes=probes
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    software = runtime_info(torch)
    old = entries(json.loads((BASE / f"binary-{software['torch']}.json").read_bytes()))
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        report = controls(args.root, old, state)
        print(report["corruptions"], report["rollback"], flush=True)
        results = []
        for panel in PANELS:
            results.extend(
                run_panel(
                    args.root,
                    panel,
                    sorted(SM89_STORAGE[panel]),
                    state,
                    pairs=PAIRS,
                    seed=SEED,
                    guard_seed=FIELD_SEED,
                )
            )
    assert software == runtime_info(torch)
    report.update(
        software=software,
        implicit_fallback=False,
        seed=SEED,
        pairs=PAIRS,
        field_seed=FIELD_SEED,
        results=results,
    )
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("replay launches", sum(r["launches"] for r in results))


if __name__ == "__main__":
    main()
