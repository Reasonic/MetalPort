from triton_export import export
from block123 import matmul
import json

print(json.dumps([
    export(matmul,[kind,kind,'*fp32','constexpr','constexpr','constexpr'],
           {'K':k,'N':3*t,'T':t},num_warps=w)
    for t,w in ((16,1),(32,4)) for k in (t,2*t) for kind in ('*bf16','*fp16')]))
