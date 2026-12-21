"""Export the same loop with two pipelined schedules."""

from pathlib import Path
import json
import dot
from triton_export import export

for stages in (2, 3):
    blob = export(
        dot.dot,
        ["*fp16", "*fp16", "*fp32", "i32", "constexpr", "constexpr", "constexpr"],
        dict(M=16, N=16, T=16),
        num_warps=1,
        num_stages=stages,
        divisible_by_16=("A", "B", "K"),
    )
    Path(f"stage-{stages}.json").write_text(json.dumps(blob))
