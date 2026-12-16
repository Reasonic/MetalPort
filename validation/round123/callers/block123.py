import triton
import triton.language as tl


@triton.jit
def matmul(X,W,Y,K: tl.constexpr,N: tl.constexpr,T: tl.constexpr):
    row = tl.program_id(0)*T + tl.arange(0,T)
    col = tl.program_id(1)*T + tl.arange(0,T)
    acc = tl.full((T,T),0,tl.float32)
    for k in tl.static_range(0,K,T):
        z = k + tl.arange(0,T)
        x = tl.load(X+row[:,None]*K+z[None,:])
        w = tl.load(W+z[:,None]*N+col[None,:])
        acc = tl.dot(x,w,acc)
    tl.store(Y+row[:,None]*N+col[None,:],acc)
