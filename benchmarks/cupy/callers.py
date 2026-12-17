"""Rebuild seven caller-defined programs from the pinned CuPy corpus.

Only data is fetched. Never import upstream Python or pass search paths or
host compiler flags to the compiler. Preserve the original literal sweep.
"""

from itertools import combinations
from math import comb

from benchmarks.compatibility.fetch import CACHE, check, download
from benchmarks.cupy.run import cases, source

CALLERS = (13, 33, 60, 72, 98, 168, 183)
HEADER = "e5e56dcb1b5ebb041659280eae665df155a45d7ae6ec7f819b0a333018b77ea2"


def predicate_header(fetch=False):
    url = cases()[72]["url"].rsplit("/", 2)[0] + "/kernel/generic_predicate.cuh"
    path = CACHE / "cp/generic_predicate.cuh"
    data = download(url, path, HEADER) if fetch else check(path.read_bytes(), HEADER)
    return data.decode()


def masks(k):
    values = [None] * comb(16, k)
    for positions in combinations(range(16), k):
        rank = sum(comb(p, j + 1) for j, p in enumerate(positions))
        values[rank] = sum(1 << p for p in positions)
    assert None not in values
    return ",".join(map(str, values))


def prepare(i, code, *, batch=4, multiply=True, bins=5, n=17):
    if i in (13, 168):
        code = code.replace("SUPPORT_MASK_VALUES", masks(4))
        if i == 13:
            code = code.replace("SUPPORT_MASK5_VALUES", masks(5))
        return code, ("--fmad=false",)
    if i == 33:
        readers = []
        for key in "XSZ":
            readers.append(
                f"__device__ __forceinline__ float read_{key.lower()}(float v) {{ return v; }}"
            )
            if key == "X":
                readers.append(
                    "__device__ __forceinline__ float write_x(float v) { return v; }"
                )
            code = code.replace(f"@{key}@", "float")
        return code.replace("@READERS@", "\n".join(readers)).replace(
            "@BATCH@", str(batch)
        ), ("--std=c++14",)
    if i == 60:
        return code.replace("DTYPE", "float").replace(
            "__MUL_NORM_DEFINE__", "#define MULTIPLY_NORM\n" if multiply else "\n"
        ), ()
    if i == 72:
        # Inline the one authenticated header. The original NVCC driver
        # options select the host compiler and are inapplicable on Metal.
        return code.replace(
            '#include "generic_predicate.cuh"',
            predicate_header().replace("#pragma once", ""),
        ), ("-std=c++17",)
    if i == 98:
        defs = dict(
            NUM_FEATURES=bins, NUM_BATCHES=2, NUM_X=n, NUM_Y=9, DATA_TYPE="float"
        )
        return "\n".join(
            [f"#define {key} {value}" for key, value in defs.items()] + ["", ""]
        ) + code, ()
    if i == 183:
        return code, (f"-DT_BINS={bins}",)
    return code, ()


def program(i, **kwargs):
    return prepare(i, source(cases()[i]), **kwargs)
