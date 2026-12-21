"""Trusted export fixture. The right input is stored in output-column order."""
import triton
import triton.language as tl


@triton.jit
def tail(A, B, C, m, n, k, T: tl.constexpr):
    i = tl.arange(0, T)
    j = tl.arange(0, T)
    acc = tl.full((T, T), 0., tl.float32)
    for step in range(tl.cdiv(k,T)):
        r = step*T + tl.arange(0,T)
        u = tl.load(A+i[:,None]*k+r[None,:],(i[:,None]<m)&(r[None,:]<k),other=0.)
        v = tl.load(B+j[:,None]*k+r[None,:],(j[:,None]<n)&(r[None,:]<k),other=0.)
        acc = tl.dot(u,tl.trans(v),acc)
    tl.store(C+i[:,None]*n+j[None,:],acc,(i[:,None]<m)&(j[None,:]<n))


if __name__=="__main__":
    import json
    from pathlib import Path
    from triton_export import export
    for stages in (1,2,3):
        blob=export(tail,["*fp16","*fp16","*fp32","i32","i32","i32","constexpr"],dict(T=16),num_warps=1,num_stages=stages)
        Path(f"tail-{stages}.json").write_text(json.dumps(blob))
