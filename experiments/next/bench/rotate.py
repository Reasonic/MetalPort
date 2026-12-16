from dense import root,mx,json,rotary,race,sample
from fusion import rounded

def rotate(y,c,s,mode):
    rows=y.shape[1]
    d=c.shape[-1]*2
    h=y.shape[-1]//d
    if not (y.shape==(1,rows,h*d) and y.dtype==mx.float16 and c.shape==s.shape==(1,rows,1,d//2)
        and c.dtype==s.dtype==mx.float32 and mode in (0,1,2,3,4,5)):
        raise ValueError('Layout')
    code=['half2(a*b-u*v,a*v+u*b)','half2(fma(a,b,-u*v),fma(a,v,u*b))',
          'half2(fma(-u,v,a*b),fma(u,b,a*v))',
          'half2(metal::precise::fma(a,b,-u*v),metal::precise::fma(u,b,a*v))','half2(p-q,r1+r2)','half2(fma(-u,v,a*b),fma(a,v,u*b))'][mode]
    barrier="volatile float p=a*b,q=u*v,r1=a*v,r2=u*b;" if mode==4 else ""
    shader=mx.fast.metal_kernel(name='packed_rope'+str(mode),input_names=['y','co','si'],output_names=['out'],source="""
        uint i=thread_position_in_grid.x;
        uint r=(i/W)*D+(i%D);
        float a=y[2*i],u=y[2*i+1],b=co[r],v=si[r];
        """+barrier+"""*reinterpret_cast<device half2*>(out+2*i)="""+code+";")
    return shader(inputs=[y,c,s],template=[('D',d//2),('W',h*d//2)],grid=(rows*h*d//2,1,1),threadgroup=(256,1,1),
       output_shapes=[(1,rows,h,d)],output_dtypes=[y.dtype])[0]
def check(rows,h,d):
    x=sample((1,rows,h*d))
    w=sample((h*d,))
    t=mx.random.normal((1,rows,1,d//2))
    c,s=mx.cos(t),mx.sin(t)
    mx.eval(x,w,c,s)
    def n():return mx.fast.rms_norm(x,w,1e-6)
    return race(dict(ref=lambda:rotary(n().reshape(1,rows,h,d),c,s),rounded=lambda:rounded(x,w,c,s),
                     **{f'pos{i}':lambda i=i:rotate(n(),c,s,i) for i in range(4)}),8)
if __name__=='__main__':
    dest=root/'evidence/next/rotate.json'
    if not dest.exists():
        data={str(shape):check(*shape) for shape in ((128,12,64),(4096,12,128),(8192,12,128))}
        dest.write_text(json.dumps(data,indent=2))
