"""Triton input for the pinned exporter on Linux."""
import triton
import triton.language as tl


@triton.jit
def rotate_tiles(x, y, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    pos = tl.program_id(0) * BLOCK
    v = tl.load(x + pos + (i ^ 1))
    tl.store(y + pos + i, v)


@triton.jit
def move_tail(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n, other=0)
    tl.store(y + i, v, mask=i < n)
