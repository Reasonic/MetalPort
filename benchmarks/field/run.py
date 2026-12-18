"""Compile an immutable real-world CUDA panel through the public compiler pipeline."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.cupy.run import reason
from benchmarks.field.corpus import LOCK, RESERVE, cases, source


def compile_entry(row):
    from metalport.compiler.frontend import from_llvm
    from metalport.compiler.raw import module

    text = source(row)
    name = row["name"]
    if row["types"]:
        name += "<" + ",".join(row["types"]) + ">"
    ir, symbols = module(text, (), (name,))
    return from_llvm(ir, symbols[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve", action="store_true")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    options = parser.parse_args()
    rows = cases(options.reserve)
    if options.fetch:
        unique = {r["url"]: r for r in rows}
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda r: source(r, True), unique.values()))
        if not options.output:
            return
    if (
        not __debug__
        or not options.output
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Need output path, active assertions and fallback disabled")
    import torch

    from metalport.benchmark import runtime_info
    from metalport.runtime import Unsupported

    assert torch.backends.mps.is_available()
    info = runtime_info(torch)
    results = []
    for i, r in enumerate(rows):
        row = dict(id=i, repo=r["repo"], name=r["name"], program=r["program"])
        stage = "lower"
        try:
            k = compile_entry(r)
            stage = "metal"
            k.compile(shared_mem=4 if k.dynamic_limit else 0)
            row.update(compiled=True, blocks=k.blocks, instructions=k.instructions)
        except Unsupported as exc:
            row.update(compiled=False, stage=stage, reason=reason(exc))
        results.append(row)
    assert info == runtime_info(torch), "Runtime changed during sweep"
    total = sum(r["compiled"] for r in results)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(
        json.dumps(
            dict(
                software=info,
                manifest=RESERVE if options.reserve else LOCK,
                implicit_fallback=False,
                compiled=total,
                rows=results,
            ),
            indent=2,
        )
        + "\n"
    )
    print(total, Counter(r.get("reason") for r in results).most_common(10))


if __name__ == "__main__":
    main()
