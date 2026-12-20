"""Run next to the MetalPort Triton exporter in a trusted Triton 3.5.1 environment."""

import json
from pathlib import Path

import dot
from triton_export import export

for dtype in ("fp16", "bf16"):
    for m, n, t, w in [
        (16, 16, 16, 1),
        (32, 32, 16, 1),
        (16, 16, 32, 1),
        (32, 32, 32, 2),
        (32, 32, 16, 4),
        (64, 32, 32, 4),
    ]:
        for stage in (2, 3, 4):
            name = f"tile-{dtype}-{m}-{n}-{t}-{w}-{stage}"
            blob = export(
                dot.dot,
                [
                    "*" + dtype,
                    "*" + dtype,
                    "*fp32",
                    "i32",
                    "constexpr",
                    "constexpr",
                    "constexpr",
                ],
                dict(M=m, N=n, T=t),
                num_warps=w,
                num_stages=stage,
                divisible_by_16=("A", "B", "K"),
            )
            assert "cp.async." in blob["llvm"]
            Path(name + ".json").write_text(json.dumps(blob))
            print(name, blob["shared"], blob["llvm"].count("cp.async"), flush=True)
