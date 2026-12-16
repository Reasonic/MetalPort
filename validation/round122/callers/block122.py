import triton
import triton.language as tl


@triton.jit
def stats(X, Y, N, B: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, B)
    x = tl.load(X + row*N + i, mask=i<N, other=0.)
    tl.store(Y + row, tl.sum(x*x, axis=0))


@triton.jit
def block_product(A, B, C, M: tl.constexpr):
    i = tl.arange(0,M)
    a = tl.load(A + i[:,None]*M + i[None,:])
    b = tl.load(B + i[:,None]*M + i[None,:])
    c = tl.dot(a, b)
    tl.store(C + i[:,None]*M + i[None,:], c)


@triton.jit
def batched_product(A, B, C, M: tl.constexpr):
    start = tl.program_id(0) * M * M
    i = tl.arange(0,M)
    coords = start + i[:,None]*M + i[None,:]
    a = tl.load(A + coords)
    b = tl.load(B + coords)
    tl.store(C + coords, tl.dot(a, b))
