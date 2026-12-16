import triton
import triton.language as tl


@triton.jit
def product(X,W,Y,M,N,K,T: tl.constexpr):
    row=tl.program_id(0)*T+tl.arange(0,T)
    col=tl.program_id(1)*T+tl.arange(0,T)
    acc=tl.full((T,T),0,tl.float32)
    for step in range(0,tl.cdiv(K,T)):
        z=step*T+tl.arange(0,T)
        x=tl.load(X+row[:,None]*K+z[None,:],mask=(row[:,None]<M)&(z[None,:]<K),other=0.)
        w=tl.load(W+z[:,None]*N+col[None,:],mask=(z[:,None]<K)&(col[None,:]<N),other=0.)
        acc=tl.dot(x,w,acc)
    tl.store(Y+row[:,None]*N+col[None,:],acc,mask=(row[:,None]<M)&(col[None,:]<N))
