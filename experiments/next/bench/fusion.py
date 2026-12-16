"""Candidate FP16 RMSNorm + interleaved RoPE in one GPU dispatch."""
from wan_mlx import mx

def norm_rotate(x,w,cos,sin):
    rows=x.shape[1]
    d=cos.shape[-1]*2
    h=x.shape[-1]//d
    assert x.shape==(1,rows,h*d) and w.shape==(h*d,) and x.dtype==w.dtype==mx.float16
    assert cos.shape==sin.shape==(1,rows,1,d//2) and cos.dtype==sin.dtype==mx.float32
    shader=mx.fast.metal_kernel(name='norm_position',input_names=['x','w','co','si'],output_names=['out'],source="""
        uint lane=thread_index_in_threadgroup;
        uint row=threadgroup_position_in_grid.x;
        uint width=x_shape[2];
        uint start=row*width;
        threadgroup float partial[8];
        float sum=0;
        for(uint i=lane;i<width;i+=256){
            float a=x[start+i];sum=fma(a,a,sum);
        }
        sum=simd_sum(sum);
        if(thread_index_in_simdgroup==0) partial[lane/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss=simd_sum(thread_index_in_simdgroup<8?partial[thread_index_in_simdgroup]:0.f);
        float inv=rsqrt(ss/float(width)+1e-6f);
        for(uint i=lane*2;i<width;i+=512){
            uint r=row*(D/2)+(i%D)/2;
            float a=half(float(x[start+i])*inv*float(w[i]));
            float b=half(float(x[start+i+1])*inv*float(w[i+1]));
            out[start+i]=half(a*co[r]-b*si[r]);
            out[start+i+1]=half(a*si[r]+b*co[r]);
        }
    """)
    def custom():
        return shader(inputs=[x,w,cos,sin],template=[('D',d)],grid=(rows*256,1,1),threadgroup=(256,1,1),
           output_shapes=[(1,rows,h,d)],output_dtypes=[x.dtype])[0]
    return custom()

def rounded(x,w,cos,sin,*,separate=False):
    """Group four adjacent channels per worker and preserve the intermediate FP16 rounding."""
    rows=x.shape[1]
    d=cos.shape[-1]*2
    h=x.shape[-1]//d
    if not (d%4==0 and h*d%128==0 and 128<=h*d<=4096 and x.shape==(1,rows,h*d)
            and w.shape==(h*d,) and x.dtype==w.dtype==mx.float16
            and cos.shape==sin.shape==(1,rows,1,d//2) and cos.dtype==sin.dtype==mx.float32):
        raise ValueError('Unsupported normalization or positional layout')
    math="""volatile float p=even*co[r+i],q=odd*si[r+i],u=odd*co[r+i],v=even*si[r+i];
            out[offset+2*i]=half(p-q);
            out[offset+2*i+1]=half(u+v);""" if separate else """
            out[offset+2*i]=half(even*co[r+i]-odd*si[r+i]);
            out[offset+2*i+1]=half(odd*co[r+i]+even*si[r+i]);"""
    shader=mx.fast.metal_kernel(name='rounded_rotate'+str(int(separate)),input_names=['x','w','co','si'],output_names=['out'],source="""
        uint row=threadgroup_position_in_grid.x;
        uint j=thread_index_in_threadgroup*4;
        uint offset=row*W+j;
        threadgroup float energy[32];
        float4 a=float4(*reinterpret_cast<device const half4*>(x+offset));
        float s=0.f;
        for(uint i=0;i<4;i++) s+=a[i]*a[i];
        s=simd_sum(s);
        if(thread_index_in_simdgroup==0)energy[j/128]=s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane=thread_index_in_simdgroup;
        s=simd_sum(lane<W/128?energy[lane]:0.f);
        float factor=metal::precise::rsqrt(s/float(W)+1e-6f);
        half4 weight=*reinterpret_cast<device const half4*>(w+j);
        float4 u=float4(half4(a*factor)*weight);
        uint r=row*(D/2)+(j%D)/2;
        for(uint i=0;i<2;i++){
            float even=u[2*i],odd=u[2*i+1];
            """+math+"""
        }
    """)
    return shader(inputs=[x,w,cos,sin],template=[('D',d),('W',h*d)],grid=(rows*h*d//4,1,1),
       threadgroup=(h*d//4,1,1),output_shapes=[(1,rows,h,d)],output_dtypes=[x.dtype])[0]
