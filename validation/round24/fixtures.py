"""Independent numerical programs, no NVIDIA dependencies during replay."""

MULTI = """import triton
import triton.language as tl

@triton.jit
def normalize(scores, probs, lengths, pitch, stride, width, TILE: tl.constexpr):
    row = tl.program_id(axis=0)
    n = tl.minimum(tl.load(lengths + row), width)
    src = scores + row * pitch
    dst = probs + row * stride
    peak = -float("inf")
    for start in range(0, width, TILE):
        col = start + tl.arange(0, TILE)
        x = tl.load(src + col, mask=col < n, other=-float("inf")).to(tl.float32)
        peak = tl.maximum(peak, tl.max(x, axis=0))
    total = 0.0
    for start in range(0, width, TILE):
        col = start + tl.arange(0, TILE)
        x = tl.load(src + col, mask=col < n, other=-float("inf")).to(tl.float32)
        total += tl.sum(tl.exp(x - peak), axis=0)
    for start in range(0, width, TILE):
        col = start + tl.arange(0, TILE)
        x = tl.load(src + col, mask=col < n, other=-float("inf")).to(tl.float32)
        p = tl.exp(x - peak) / total
        tl.store(dst + col, tl.where(col < n, p, 0.0), mask=col < width)
"""

CAUSAL = MULTI.replace('lengths, ', '').replace('tl.load(lengths + row)', 'row + 1')
DENSE = CAUSAL.replace('tl.minimum(row + 1, width)', 'width').replace('tl.where(col < n, p, 0.0)', 'p')
SINGLE = """import triton
import triton.language as tl

@triton.jit
def normalize(x, y, sx, sy, N, B: tl.constexpr):
    rid = tl.program_id(0)
    offsets = tl.arange(0, B)
    valid = offsets < N
    values = tl.load(x + rid * sx + offsets, mask=valid, other=-float('inf')).to(tl.float32)
    top = tl.max(values, 0)
    exp = tl.exp(values - top)
    weights = exp / tl.sum(exp, 0)
    tl.store(y + rid * sy + offsets, weights, mask=valid)
"""
