"""RawKernel source translation and real MPS pipeline compilation, without launching unknown code."""

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.compatibility.fetch import CACHE, check, digest, download, extract

HERE = Path(__file__).resolve().parent
LOCK = "a0ecdc01b2ad978ec184268c9dbdfbf8a345fa3af78de2eff82cec91a6b9c293"


def cases():
    rows = json.loads(check((HERE / "kernels.json").read_bytes(), LOCK))
    assert len(rows) == 200 and len({(x["digest"], x["name"]) for x in rows}) == 200
    return rows


def source(case, fetch=False):
    p = CACHE / "cp" / (case["key"] + ".txt")
    data = (
        download(case["url"], p, case["file"])
        if fetch
        else check(p.read_bytes(), case["file"])
    )
    return next(
        x["src"]
        for x in extract(data, True)
        if x["line"] == case["line"] and digest(x["src"]) == case["digest"]
    )


def reason(exc):
    msg = re.sub(r"0x[0-9a-fA-F]{9,}", "<address>", str(exc))
    if "error: " in msg:
        msg = msg.split("error: ", 1)[1]
    return msg.splitlines()[0][:150] if msg else type(exc).__name__


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, nargs="?")
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--callers",
        action="store_true",
        help="Restore seven pinned caller configurations",
    )
    p.add_argument(
        "--repairs",
        action="store_true",
        help="Separate experimental run with source edits to cases 5 and 104",
    )
    args = p.parse_args()
    if args.repairs:
        args.callers = True
        from benchmarks.cupy.recovery import snapshot_solver, repair_sort

        repairs = {5: snapshot_solver, 104: repair_sort}
    if args.callers:
        from benchmarks.cupy.callers import CALLERS, predicate_header, prepare

        predicate_header(args.fetch)
    if args.fetch:
        sources = {c["key"]: c for c in cases()}
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda c: source(c, True), sources.values()))
        if not args.dest:
            return
    if (
        not args.dest
        or not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        p.error("Supply output path, enable assertions and disable MPS fallback")
    import torch

    import metalport
    from metalport import cupy_ops as cp
    from metalport.benchmark import runtime_info
    from metalport.compiler import use_compiler
    from metalport.runtime import Unsupported

    assert torch.backends.mps.is_available()
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for i, c in enumerate(cases()):
            row = dict(id=i, repo=c["repo"], name=c["name"])
            src = source(c)
            options = ()
            if args.callers and i in CALLERS:
                src, options = prepare(i, src)
                row["source_sha256"] = digest(src)
                row["options"] = options
            if args.repairs and i in repairs:
                src = repairs[i](src)
                row.update(repair=repairs[i].__name__, source_sha256=digest(src))
            before = state.counts["cupy/compile_llvm_metal"]
            try:
                op = cp.RawKernel(src, c["name"], options=options)
                op.compile()
                assert state.counts["cupy/compile_llvm_metal"] == before + 1
                row.update(compiled=True)
            except Unsupported as e:
                row.update(compiled=False, reason=reason(e))
            rows.append(row)
    result = dict(
        software=runtime_info(torch),
        manifest=LOCK,
        implicit_fallback=False,
        compiled=sum(r["compiled"] for r in rows),
        rows=rows,
    )
    if args.callers:
        result["caller_profiles"] = list(CALLERS)
    if args.repairs:
        result["source_repairs"] = list(repairs)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(json.dumps(result, indent=2) + "\n")
    print(result["compiled"], Counter(r.get("reason") for r in rows).most_common(12))


if __name__ == "__main__":
    main()
