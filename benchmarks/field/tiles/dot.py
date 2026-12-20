import triton
import triton.language as tl


@triton.jit
def dot(A, B, C, K, M: tl.constexpr, N: tl.constexpr, T: tl.constexpr):
    i = tl.arange(0, M)
    j = tl.arange(0, N)
    k = tl.arange(0, T)
    a = A
    b = B
    stride = K
    acc = tl.full((M, N), 0.0, tl.float32)
    for step in range(K // T):
        r = step * T + k
        u = tl.load(a + i[:, None] * stride + r[None, :])
        v = tl.load(b + r[:, None] * N + j[None, :])
        acc = tl.dot(u, v, acc)
    tl.store(C + i[:, None] * N + j[None, :], acc)
