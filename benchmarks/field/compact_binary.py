"""Pair each numbered check with two real kernels and challenge their exit tables."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import sass, use_compiler
from metalport.runtime import Unsupported
from benchmarks.compatibility.fetch import digest
from benchmarks.field.binary import PANELS, cases, launch, prepare


def exits(data):
    # The loader already validated this file. Cross-check each metadata
    # pointer by moving just that EXIT offset by one instruction.
    sh = sass._ELF.unpack_from(data)[6]
    info = sass._SECTION.unpack_from(data, sh + 64 * 6)
    start, length = info[4:6]
    end = start + length
    if data[end - 8 : end] == bytes.fromhex("041e040000000000"):
        end -= 8
    if data[end - 4 : end] == bytes.fromhex("01040000"):
        end -= 4
    count = len(sass._module(data)[3])
    assert 1 <= count <= 8
    for n in range(1, count + 1):
        copy = bytearray(data)
        copy[end - 4 * n] ^= 16
        try:
            sass.translate(bytes(copy))
        except Unsupported as error:
            assert "Mismatched SASS exit table" in str(error)
        else:
            raise AssertionError("Accepted inconsistent exit offset")
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache/binary"))
    p.add_argument("--seed", type=int, default=410873)
    args = p.parse_args()
    assert __debug__ and torch.backends.mps.is_available()
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    torch.set_num_threads(1)
    records = json.loads(args.baseline.read_bytes())
    refs = {
        (r["panel"], r["id"]): r for batch in records["rounds"] for r in batch["rows"]
    }
    tests = {panel: cases(panel, args.seed) for panel in PANELS}
    report = dict(
        software=runtime_info(torch), seed=args.seed, implicit_fallback=False, rounds=[]
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for i in range(200):
            group = {}
            for panel in PANELS:
                ref = refs[panel, i]
                path = args.root / panel / f"{i}.cubin"
                data = path.read_bytes()
                assert digest(data) == ref["sha256"]["cubin"]
                rejection = ref["results"]["cubin"].get("rejected")
                try:
                    op = prepare(path, "sass", state)
                except Unsupported as exc:
                    assert rejection == str(exc).splitlines()[0][:120]
                    path = path.with_suffix(".plain.fatbin")
                    assert digest(path.read_bytes()) == ref["sha256"]["plain.fatbin"]
                    op = prepare(path, "fatbin_ptx", state)
                    metadata = dict(route="ptx", reason=rejection)
                else:
                    assert not rejection
                    metadata = dict(route="sass", rejected_offsets=exits(data))
                group[panel] = dict(
                    **metadata, **launch(op, state, panel, i, tests[panel][i])
                )
            report["rounds"].append(dict(number=i + 1, **group))
            print(i + 1, *(r["route"] for r in group.values()), flush=True)
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
