"""Checked, read-only FP32 linear texture sampling for CuPy source kernels."""

from dataclasses import dataclass

from .ir import _type, require


@dataclass(frozen=True)
class LinearTexture:
    tensor: object
    normalized: bool
    address: str


def bind(args, specs):
    import torch

    args = list(args)
    metadata = []
    for index, (rank, channels) in specs:
        tex = args[index]
        require(
            type(tex) is LinearTexture
            and type(tex.normalized) is bool
            and type(tex.address) is str
            and tex.address in ("clamp", "border"),
            "Supply an explicit clamp or zero-border linear texture",
        )
        x = tex.tensor
        require(
            type(x) is torch.Tensor
            and x.is_mps
            and x.dtype == torch.float32
            and x.is_contiguous()
            and not x.requires_grad
            and x.ndim == rank + (channels > 1)
            and (channels == 1 or x.shape[-1] == channels)
            and 0 < x.numel() <= 2**26
            and max(x.shape) <= 2**20,
            "Invalid texture dimensions",
        )
        shape = list(reversed(x.shape[:rank])) + [1] * (3 - rank)
        metadata.append(
            torch.tensor(
                [*shape, channels, tex.normalized, tex.address == "border"],
                device="mps",
                dtype=torch.int32,
            )
        )
        args[index] = x
    return args, metadata


def sample(gen, i, args):
    require(not gen.warps and _type(i) == "float" and len(args) == 7)
    source, *coords, rank, channels, component = args
    require(
        source in gen.args
        and _type(source) == "ptr"
        and all(_type(c) == "float" for c in coords)
        and all(
            _type(c) == "i32" and c.value_kind.name == "constant_int"
            for c in (rank, channels, component)
        )
    )
    dims, width, j = [v.get_constant_value() for v in (rank, channels, component)]
    slot = gen.ptr[source]
    require(
        dims in (1, 3)
        and width in (1, 4)
        and j < width
        and gen.textures.setdefault(slot, (dims, width)) == (dims, width)
        and gen.access.setdefault(slot, ("read", "float")) == ("read", "float")
    )
    point = "float3(" + ",".join(gen.value(c) for c in coords) + ")"
    gen.code.append(f"if(!all(isfinite({point})))" + "{fail(4u);return;}")
    return f"mp_sample(b{slot},tex{slot},{point},{j}u)"


CUDA = r"""
typedef const float* cudaTextureObject_t;
extern "C" __device__ float mp_sample_linear(cudaTextureObject_t,float,float,float,int,int,int);
template<class T> __device__ T tex1D(cudaTextureObject_t,float);
template<> __device__ __forceinline__ float tex1D<float>(cudaTextureObject_t a,float x){
    return mp_sample_linear(a,x,.5f,.5f,1,1,0);
}
template<class T> __device__ T tex3D(cudaTextureObject_t,float,float,float);
template<> __device__ __forceinline__ float tex3D<float>(cudaTextureObject_t a,float x,float y,float z){
    return mp_sample_linear(a,x,y,z,3,1,0);
}
template<> __device__ __forceinline__ float4 tex3D<float4>(cudaTextureObject_t a,float x,float y,float z){
    return make_float4(mp_sample_linear(a,x,y,z,3,4,0),mp_sample_linear(a,x,y,z,3,4,1),
                       mp_sample_linear(a,x,y,z,3,4,2),mp_sample_linear(a,x,y,z,3,4,3));
}
"""
MSL = r"""
inline float mp_sample(device const uint* src,constant int* desc,float3 xyz,uint component){
    int3 dims=int3(desc[0],desc[1],desc[2]);
    float3 p=clamp((desc[4] ? xyz*float3(dims) : xyz)-0.5f,float3(-1.f),float3(dims));
    int3 base=int3(floor(p));
    float3 w=p-float3(base);
    float sum=0.f;
    for(int k=0;k<8;k++){
        int3 delta=int3(k&1,(k>>1)&1,(k>>2)&1);
        int3 q=base+delta;
        int3 bounded=clamp(q,int3(0),dims-1);
        if(desc[5] && any(q!=bounded))continue;
        float3 weight=select(1.f-w,w,delta!=0);
        uint idx=uint((bounded.z*dims.y+bounded.y)*dims.x+bounded.x)*uint(desc[3])+component;
        float amount=weight.x*weight.y*weight.z;
        if(amount>0.f)sum+=amount*as_type<float>(src[idx]);
    }
    return sum;
}
"""
