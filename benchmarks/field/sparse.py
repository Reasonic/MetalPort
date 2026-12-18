"""Recover the missing sparse index ABI from the project's own pinned header."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.compatibility.fetch import check, digest, download
from benchmarks.field.corpus import CACHE, fragment_text, profile, source
from benchmarks.field.run import compile_entry
from benchmarks.field.verify import entry_name, read

COMMON = "46903414685f1f7d252992c95cd91aa5333f269750a09abd51b957da712a9633"
URL = "https://raw.githubusercontent.com/microsoft/CNTK/10a8ffcf50d7b9225f3236ffcfdc422b2014fb92/Source/Math/CommonMatrix.h"


def header(sha, fetch=False):
    assert sha == COMMON
    path = CACHE / "CommonMatrix.h"
    data = download(URL, path, sha) if fetch else check(path.read_bytes(), sha)
    lines = data.decode().splitlines()
    return "".join(lines[i - 1].split("//")[0].rstrip() + "\n" for i in (42, 46, 47))


TENSOR = "4efd0b402a1ae2c777b9d4703a1bebe8d2673608cf64b4882461fbd9cc896c96"
KERNELS = "c2b5a945fa61ad65dbe594e11f7b0f2e77c5774de33a854c4364e1cfb2155c07"


def helpers(sha, fetch=False):
    assert sha == TENSOR
    path = CACHE / "TensorOps.h"
    data = (
        download(URL.replace("CommonMatrix.h", "TensorOps.h"), path, sha)
        if fetch
        else check(path.read_bytes(), sha)
    )
    lines = data.decode().splitlines()

    # Retain only the float overloads since all template arguments are float.
    def overload(n, call):
        # Expand the upstream token-pasting macro at these three fixed
        # sites. MetalPort deliberately disallows raw ## in user macros.
        name = lines[call - 1].split("(")[1].split(")")[0]
        assert name in ("pow", "fabs", "sqrt")
        return (
            " ".join(
                line.strip().removesuffix(chr(92)).replace("x##", name)
                for line in lines[n : n + 4]
            )
            + "\n"
        )

    funcs = check(
        (CACHE / "blobs" / "59edf814b59c0cd72ec77df891c2157dae3176c9").read_bytes(),
        KERNELS,
    )
    return (
        overload(37, 50)
        + overload(37, 51)
        + "\n".join(lines[178:181])
        + "\n"
        + overload(192, 209)
        + "\n".join(funcs.decode().splitlines()[1543:1563])
        + "\n"
    ).replace("DECL ", "inline __device__ ")


def records(fetch=False, full=False):
    extra = header(COMMON, fetch)
    prefix = helpers(TENSOR, fetch) if full else ""
    pool = json.loads(
        check((CACHE / "pool.json").read_bytes(), read("selection")["pool_sha256"])
    )
    cases = []
    for i, row in enumerate(pool):
        if row["repo"] != "microsoft/CNTK":
            continue
        code = source(row)
        if "GPUSPARSE_INDEX_TYPE" not in code:
            continue
        case = dict(row, pool_id=i, common_matrix=COMMON)
        if full:
            case["tensor_ops"] = TENSOR
            code = profile(row["repo"], prefix + fragment_text(row))
        case["program"] = digest(extra + code)
        cases.append(case)
    assert len(cases) == 29
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("output", type=Path, nargs="?")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    cases = records(args.fetch, args.full)
    if not args.output:
        (CACHE / ("sparse-full.json" if args.full else "sparse.json")).write_text(
            json.dumps(cases)
        )
        return
    import torch

    from metalport.benchmark import runtime_info
    from metalport.runtime import Unsupported

    assert (
        torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    info = runtime_info(torch)
    results = []
    for row in cases:
        result = dict(id=row["pool_id"], entry=entry_name(row), program=row["program"])
        try:
            k = compile_entry(row)
            k.compile(shared_mem=4 if k.dynamic_limit else 0)
            result.update(compiled=True, blocks=k.blocks, instructions=k.instructions)
        except Unsupported as exc:
            result.update(compiled=False, reason=str(exc)[:150])
            print(result["id"], result["reason"])
        results.append(result)
    assert info == runtime_info(torch)
    args.output.write_text(
        json.dumps(
            dict(
                software=info,
                implicit_fallback=False,
                common_matrix=COMMON,
                tensor_ops=TENSOR if args.full else None,
                rows=results,
            ),
            indent=2,
        )
        + "\n"
    )
    print(sum(v["compiled"] for v in results), len(results))


if __name__ == "__main__":
    main()
