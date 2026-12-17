"""Run next to move.py and metalport/compiler/triton_export.py on Linux."""

import json
from triton_export import export
from move import rotate_tiles, move_tail

print(
    json.dumps(
        [
            export(fn, [kind, kind, *extra, "constexpr"], {"BLOCK": 128}, num_warps=4)
            for kind in ("*fp16", "*bf16", "*fp32", "*i32", "*i64")
            for fn, extra in ((rotate_tiles, []), (move_tail, ["i32"]))
        ]
    )
)
