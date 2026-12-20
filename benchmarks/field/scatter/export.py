"""Offline producer for the Triton masked atomic tests."""

import json
from pathlib import Path

from atomics import observe, scatter
from triton_export import export

for dtype in ("i32", "i64", "fp32"):
    for fn, count in (
        (scatter, {"i32": 6, "i64": 4, "fp32": 1}[dtype]),
        (observe, {"i32": 2, "i64": 1, "fp32": 1}[dtype]),
    ):
        for op in range(count):
            for block, warps in ((32, 1), (128, 2), (512, 4)):
                sig = ["*" + dtype] * (2 if fn is scatter else 3)
                sig += ["i32", "i32", "constexpr", "constexpr"]
                blob = export(fn, sig, dict(BLOCK=block, OP=op), num_warps=warps)
                p = Path(f"{blob['name']}-{dtype}-{op}-{block}.json")
                p.write_text(json.dumps(blob))
                print(p, flush=True)
