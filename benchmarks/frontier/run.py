"""Extended compiler measurements. Translation and execution are separate gates."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from benchmarks.compatibility.run import attention
from benchmarks.compatibility.run import triton as check_triton
from benchmarks.cupy.run import reason
from benchmarks.frontier.fetch import CUDA, DATA, TRITON, kernels, triton
from metalport.benchmark import runtime_info
from metalport.compiler import cuda, use_compiler
from metalport.extension_ops import load_inline
from metalport.runtime import Unsupported


def layouts():
    for i in range(200):
        h = (4, 8)[i % 2]
        yield dict(
            b=1 + i % 2,
            h=h,
            kv=(1, 2, h)[i % 3],
            m=(1, 7, 17, 43, 65, 97, 129)[i % 7],
            n=(53, 93, 137, 151, 255)[i // 40],
            d=(16, 32, 64, 96, 128)[(i // 2) % 5],
            dv=(16, 32, 64, 128)[(i // 5) % 4],
            dtype=("float32", "bfloat16", "float16")[i % 3],
            mode=(
                "dense",
                "causal",
                "local",
                "alibi",
                "softcap",
                "document",
                "prefix",
                "relative",
                "bucket",
                "sparse",
            )[i % 10],
        )


def run(suite, case, i):
    if suite == "U01":
        # Extract just the named device definition and any preceding helpers.
        import re

        src = case["src"]
        m = re.search(
            r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+"
            + re.escape(case["name"])
            + r"\s*\([^)]*\)\s*\{",
            src,
        )
        if not m:
            raise Unsupported("Missing definition")
        depth = 1
        for k in range(m.end(), len(src)):
            depth += (src[k] == "{") - (src[k] == "}")
            if depth == 0:
                break
        p = cuda(src[: k + 1], case["name"])
        p.compile(shared_mem=4 if p.dynamic_limit else 0)
    elif suite == "U03":
        if not case["options"] or not case["options"].get("functions"):
            raise Unsupported("Nonliteral binding options")
        names = case["options"]["functions"]
        mod = load_inline(
            cpp_sources=case["cpp"], cuda_sources=case["src"], **case["options"]
        )
        if not all(
            callable(getattr(mod, name)) and getattr(mod, name).__name__ != "reject"
            for name in ([names] if isinstance(names, str) else names)
        ):
            raise Unsupported("Unavailable binding")
    elif suite == "U02":
        c, a = case
        if "error" in a:
            raise Unsupported("Upstream export failed")
        return check_triton(c, 234000 + i, a)
    elif suite == "U07":
        return attention(case, 234000 + i)
    else:
        raise ValueError(suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("suites", nargs="*")
    args = parser.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        parser.error("Requires MPS with assertions and fallback disabled")
    args.dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for suite in args.suites or ["U01", "U03", "U07", "U02"]:
        if suite in ("U01", "U03"):
            cases = list(kernels())
        elif suite == "U02":
            cases = list(
                zip(
                    triton(),
                    json.loads((DATA / "exports.json").read_text()),
                    strict=True,
                )
            )
        else:
            cases = list(layouts())
        assert len(cases) == 200
        report = dict(
            software=runtime_info(torch),
            suite=suite,
            implicit_fallback=False,
            rows=[],
            manifest=dict(U01=CUDA, U03=CUDA, U02=TRITON).get(suite),
        )
        with use_compiler(), torch.inference_mode(), metalport.enable("mps") as state:
            for i, case in enumerate(cases):
                row = dict(id=i)
                if suite == "U07":
                    row.update(case)
                if suite in ("U01", "U03"):
                    row["known"] = case["known"]
                before = sum(state.counts.values())
                try:
                    error = run(suite, case, i)
                    if error is not None:
                        row.update(
                            error=error, calls=sum(state.counts.values()) - before
                        )
                        assert row["calls"] > 0
                    row["passed"] = True
                except (
                    RuntimeError,
                    ValueError,
                    KeyError,
                    AssertionError,
                    TypeError,
                    AttributeError,
                    IndexError,
                    NotImplementedError,
                ) as exc:
                    row.update(passed=False, reason=reason(exc))
                report["rows"].append(row)
        report["passed"] = sum(r["passed"] for r in report["rows"])
        print(suite, report["passed"], flush=True)
        (args.dest / (suite + ".json")).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
