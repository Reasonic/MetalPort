import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({'BLOCK': 64}, num_warps=2, num_stages=2),
             triton.Config({'BLOCK': 128}, num_warps=4),
             triton.Config({'BLOCK': 256}, num_warps=8)],
    key=['n'])
@triton.jit
def transform(x, y, n, BLOCK: tl.constexpr):
    idx=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    a=tl.load(x+idx,mask=idx<n,other=0.)
    tl.store(y+idx,tl.where(a>0,a*.125,-a),mask=idx<n)


def run(x):
    out=x.new_empty(x.shape)
    transform[lambda meta: (triton.cdiv(x.numel(),meta['BLOCK']),)](x,out,x.numel())
    return out
