"""Run with the standalone triton_export.py and callers/ on the search path."""
import json
from triton_export import export
from triton121 import weighted, row_sum

print(json.dumps([
    export(weighted, ['*fp32']*3+['i32','i32','constexpr'], {'BLOCK':128}),
    export(row_sum, ['*fp32']*2+['i32','constexpr'], {'BLOCK':32}, num_warps=1)
]))
