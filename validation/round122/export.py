"""Upstream compiler process for reductions and half matrix products."""
from triton_export import export
from block122 import stats,block_product,batched_product
import json

print(json.dumps([
    *[export(stats,['*fp32','*fp32','i32','constexpr'],{'B':w*32},num_warps=w) for w in (2,4,8)],
    *[export(block_product,['*fp16','*fp16','*fp32','constexpr'],{'M':m},num_warps=w)
      for m,w in ((16,1),(32,4))],
    *[export(batched_product,["*fp16","*fp16","*fp32","constexpr"],{"M":m},num_warps=w)
      for m,w in ((16,1),(32,4))]
]))
