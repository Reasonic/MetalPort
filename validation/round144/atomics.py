"""Contended CuPy half addition with observable old values and rollback."""

import torch
from common import setup, step, gpu, check
from metalport import cupy_ops as cp
from metalport.runtime import Unsupported

with setup("pvcnn") as state:
    with step(state, 155, "CuPy half atomic collisions and rollback", "U04") as rows:
        op = cp.RawKernel(
            """extern "C" __global__ void update(half *dest,half *old,int n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    old[i]=atomicAdd(dest+i%n,half(1));
  }""",
            "update",
        )
        for n in (1, 2, 3, 17, 64, 127):
            buf = gpu(torch.full((n + 2,), -3, dtype=torch.half))
            old = torch.zeros(1024, dtype=torch.half, device="mps")
            op((8,), (128,), (buf[1:-1], old, cp.int32(n)))
            ref = torch.full_like(buf.cpu(), -3)
            ref[1:-1] += torch.bincount(torch.arange(1024) % n).half()
            err = check(buf, ref, 0, 0)
            expected = torch.arange(1024) // n - 3
            assert torch.equal(old.cpu().sort().values, expected.half())
            prior = buf.clone()
            try:
                op((8,), (128,), (buf[1:-1], old, cp.int32(n + 1)))
            except Unsupported as exc:
                assert "out of bounds" in str(exc)
            else:
                raise AssertionError("expected bounds failure")
            assert torch.equal(buf, prior) and torch.equal(
                old.cpu().sort().values, expected.half()
            )
            rows.append(dict(n=n, error=err, rollback=True))
