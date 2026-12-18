"""Probe alternate template type bindings, separated from the two locked base panels."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from benchmarks.cupy.run import reason
from benchmarks.field.corpus import CACHE, LOCK, RESERVE, cases
from benchmarks.field.run import compile_entry


def pool():
    for reserve in (False, True):
        for i, item in enumerate(cases(reserve)):
            if item["types"]:
                for t in ("double", "int"):
                    yield reserve, i, dict(item, types=[t] * len(item["types"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("oracle", type=Path, nargs="?")
    p.add_argument("dest", type=Path, nargs="?")
    a = p.parse_args()
    cases = list(pool())
    if a.prepare:
        (CACHE / "types.json").write_text(json.dumps([s for _, _, s in cases]))
        return
    import torch

    from metalport.benchmark import runtime_info
    from metalport.runtime import Unsupported

    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    info = runtime_info(torch)
    nv = json.loads(a.oracle.read_text())
    result = []
    for j, ((reserve, i, r), v) in enumerate(zip(cases, nv["rows"], strict=True)):
        assert v["id"] == j
        if not v["compiled"]:
            continue
        assert (
            v["entry"] == r["name"] + "<" + ",".join(r["types"]) + ">"
            and r["program"] == v["program"]
            and v["ptx"]
        )
        out = dict(
            reserve=reserve, id=i, entry=v["entry"], binding=r["types"][0], ptx=v["ptx"]
        )
        try:
            k = compile_entry(r)
            k.compile(shared_mem=4 if k.dynamic_limit else 0)
            out["compiled"] = True
        except Unsupported as exc:
            out.update(compiled=False, reason=reason(exc))
        result.append(out)
    assert runtime_info(torch) == info
    status = Counter((r["binding"], r["compiled"]) for r in result)
    misses = Counter(r["reason"] for r in result if not r["compiled"])
    print(status, misses.most_common(12))
    a.dest.write_text(
        json.dumps(
            dict(
                software=info,
                implicit_fallback=False,
                panels=[LOCK, RESERVE],
                candidates=len(cases),
                nvrtc=len(result),
                rows=result,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
