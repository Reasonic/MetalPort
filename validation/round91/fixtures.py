"""Independent register recurrences with launch-selected constexpr limits."""
TRITON='''import triton
import triton.language as tl

@triton.jit
def relax(x,y,n,B:tl.constexpr,STEPS:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    valid=i<n
    v=tl.load(x+i,mask=valid,other=0.).to(tl.float32)
    r=v
    for j in tl.static_range(STEPS):
        r=r*0.5+v
    tl.store(y+i,r,mask=valid)

@triton.jit
def zigzag(x,y,n,END:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    m=i<n
    v=tl.load(x+i,mask=m,other=0.).to(tl.float32)
    a=v
    for j in tl.static_range(1,END,2):
        if j%4==1:
            a=a+v*0.25
        else:
            a=a*0.5-v
    tl.store(y+i,a,mask=m)
'''
