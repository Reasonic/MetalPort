import triton
import triton.language as tl


@triton.jit
def rms_residual(a, pa, b, pb, y, py, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    ss = 0.0
    count = 0.0
    for start in range(0, width, BLOCK):
        idx = start + lanes
        mask = idx < width
        x = tl.load(a + row * pa + idx, mask=mask, other=0.).to(tl.float32)
        r = tl.load(b + row * pb + idx, mask=mask, other=0.).to(tl.float32)
        z = x + r
        ss += tl.sum(z * z, axis=0)
        count += tl.sum(tl.where(mask, 1.0, 0.0), axis=0)
    scale = tl.rsqrt(ss / count + 0.00001)
    for start in range(0, width, BLOCK):
        idx = start + lanes
        mask = idx < width
        x = tl.load(a + row * pa + idx, mask=mask, other=0.).to(tl.float32)
        r = tl.load(b + row * pb + idx, mask=mask, other=0.).to(tl.float32)
        tl.store(y + row * py + idx, (x + r) * scale, mask=mask)
