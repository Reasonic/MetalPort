import triton
import triton.language as tl


@triton.jit
def tiled(x, sx, y, sy, out, so, n, B: tl.constexpr):
    row = tl.program_id(0)
    x += row * sx
    y += row * sy
    out += row * so
    for tile in tl.range(tl.cdiv(n, B)):
        idx = tl.arange(0, B) + tile * B
        valid = idx < n
        a = tl.load(x + idx, mask=valid, other=0).to(tl.float32)
        b = tl.load(y + idx, mask=valid, other=0).to(tl.float32)
        delta = a - b
        tl.store(out + idx, delta * delta + a * 0.5, mask=valid)
