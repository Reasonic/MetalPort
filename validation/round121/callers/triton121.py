import triton
import triton.language as tl


@triton.jit
def weighted(X, Y, Z, N, steps, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = lane < N
    x = tl.load(X + lane, mask=live, other=0.)
    y = tl.load(Y + lane, mask=live, other=0.)
    for j in range(steps):
        x = tl.where(x > y, x * 0.5 + y, x - y * 0.25)
    tl.store(Z + lane, x, mask=live)


@triton.jit
def row_sum(X, Y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + idx, mask=idx < N, other=0.0)
    tl.store(Y + row, tl.sum(x * x, axis=0))


def run(x, y, steps):
    z = x.new_empty(x.shape)
    n = x.numel()
    weighted[(triton.cdiv(n, 128),)](x, y, z, n, steps, BLOCK=128)
    out = x.new_empty((x.shape[0],))
    row_sum[(x.shape[0],)](z, out, x.shape[1], BLOCK=32, num_warps=1)
    return z, out
