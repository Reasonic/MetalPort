from rotate import root,mx,rotate,json,rotary,race,sample
from fusion import rounded
def check(rows,h,d):
    x=sample((1,rows,h*d))
    w=sample((h*d,))
    t=mx.random.normal((1,rows,1,d//2))
    c,s=mx.cos(t),mx.sin(t)
    mx.eval(x,w,c,s)
    def n():return mx.fast.rms_norm(x,w,1e-6)
    return race(dict(ref=lambda:rotary(n().reshape(1,rows,h,d),c,s),
                     fused=lambda:rounded(x,w,c,s,separate=True)),8)
if __name__=='__main__':
    dest=root/'evidence/next/separate.json'
    if not dest.exists():
        data={str(shape):check(*shape) for shape in ((128,12,64),(4096,12,128),(8192,12,128))}
        dest.write_text(json.dumps(data,indent=2))
