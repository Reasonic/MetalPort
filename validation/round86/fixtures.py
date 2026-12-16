"""Unseen tensor bindings and compile-time branches."""
from validation.round85.fixtures import SOURCES

DECL='torch::Tensor apply_tile(torch::Tensor left, torch::Tensor right);'
def wrapper(name):
    block={'cascade':64,'pingpong':128}[name]
    grid='groups' if name=='cascade' else '(length+width-1)/width'
    groups='const int groups=(length+width-1)/width;' if name=='cascade' else ''
    return SOURCES[name]+f'''
torch::Tensor apply_tile(torch::Tensor left, torch::Tensor right) {{
    auto result=torch::empty_like(left);
    const int length=left.numel();
    constexpr int width={block};
    {groups}
    {name}<<<{grid}, width>>>(right.data_ptr<float>(),left.data_ptr<float>(),result.data_ptr<float>(),length);
    return result;
}}'''

TRITON='''import triton
import triton.language as tl

@triton.jit
def alternate(x,y,n,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    m=i<n
    v=tl.load(x+i,mask=m,other=0.).to(tl.float32)
    a=v
    for j in tl.static_range(1,7):
        if j % 2 == 0:
            a=a*0.5+v
        else:
            a=a-v*0.25
    tl.store(y+i,a,mask=m)

@triton.jit
def taper(x,y,n,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    m=i<n
    v=tl.load(x+i,mask=m,other=0.).to(tl.float32)
    a=v
    for j in tl.static_range(8,0,-2):
        if j > 4:
            a=a+v
        else:
            a=a*0.5
        a+=v
    tl.store(y+i,a,mask=m)
'''
