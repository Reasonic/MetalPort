"""Compile device C++ using Clang's CUDA frontend. No host linking or JIT."""
from functools import lru_cache
import os
import json
import re
import shutil
import subprocess

from ..runtime import Unsupported
from .ir import lower, require

_PRELUDE = r"""
#define NULL nullptr
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __constant__ __attribute__((constant))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline
// CUDA built-ins are objects. Host code can legally shadow their names.
#define MP_AXIS(reg,axis) \
    __declspec(property(get=read_##axis)) unsigned axis; \
    __device__ static unsigned read_##axis(){return __nvvm_read_ptx_sreg_##reg##_##axis();}
#define MP_DIM(reg,name) \
    struct mp_##reg {MP_AXIS(reg,x) MP_AXIS(reg,y) MP_AXIS(reg,z)}; \
    extern __device__ const mp_##reg name;
MP_DIM(ctaid,blockIdx)
MP_DIM(ntid,blockDim)
MP_DIM(nctaid,gridDim)
MP_DIM(tid,threadIdx)
#undef MP_AXIS
#undef MP_DIM
extern "C" __device__ void mp_assert(int);
extern "C" __device__ void __threadfence();
#define assert(test) mp_assert(int(bool(test)))
extern "C" __device__ void mp_syncwarp(unsigned);
__device__ __forceinline__ void __syncwarp(unsigned m=0xffffffffu){mp_syncwarp(m);}
__device__ __forceinline__ bool isfinite(float x){
    return (__builtin_bit_cast(unsigned int,x) & 0x7f800000u) != 0x7f800000u;
}
#define __host__ __attribute__((host))
namespace std {
template<class T> __host__ __device__ inline T max(T a,T b){return a<b?b:a;}
template<class T> __host__ __device__ inline T min(T a,T b){return b<a?b:a;}
}
typedef unsigned long long size_t;
typedef unsigned int uint;
typedef _Float16 half;
typedef _Float16 __half;
__device__ __forceinline__ void *memcpy(void *d,const void *s,size_t n){
    return __builtin_memcpy(d,s,n);
}
template<class T> __device__ __forceinline__ T __ldcg(const T* p){return *p;}
template<class T> __device__ __forceinline__ T __ldg(const T* p){return *p;}
typedef unsigned char uchar;
#define MP_VEC(T) \
struct alignas(2*sizeof(T)) T##2 { T x,y; }; \
struct T##3 { T x,y,z; }; \
struct alignas(4*sizeof(T)) T##4 { T x,y,z,w; }; \
__device__ __forceinline__ T##2 make_##T##2(T x,T y){return {x,y};} \
__device__ __forceinline__ T##3 make_##T##3(T x,T y,T z){return {x,y,z};} \
__device__ __forceinline__ T##4 make_##T##4(T x,T y,T z,T w){return {x,y,z,w};}
MP_VEC(float)
MP_VEC(uint)
MP_VEC(int)
typedef unsigned short ushort;
MP_VEC(short)
MP_VEC(ushort)
MP_VEC(uchar)
MP_VEC(char)
#undef MP_VEC
// Carry packed bits unchanged to the same Metal operation used by PTX.
extern "C" __device__ uint mp_funnel_l_wrap(uint,uint,uint);
__device__ __forceinline__ uint __funnelshift_l(uint a,uint b,uint c){return mp_funnel_l_wrap(a,b,c);}
extern "C" __device__ uint mp_funnel_l_clamp(uint,uint,uint);
__device__ __forceinline__ uint __funnelshift_lc(uint a,uint b,uint c){return mp_funnel_l_clamp(a,b,c);}
extern "C" __device__ uint mp_funnel_r_wrap(uint,uint,uint);
__device__ __forceinline__ uint __funnelshift_r(uint a,uint b,uint c){return mp_funnel_r_wrap(a,b,c);}
extern "C" __device__ uint mp_funnel_r_clamp(uint,uint,uint);
__device__ __forceinline__ uint __funnelshift_rc(uint a,uint b,uint c){return mp_funnel_r_clamp(a,b,c);}
extern "C" __device__ uint mp_prmt(uint,uint,uint);
__device__ __forceinline__ uint __byte_perm(uint a,uint b,uint s){return mp_prmt(a,b,s&0x7777u);}
extern "C" __device__ int mp_dp4a_ss(int,int,int);
extern "C" __device__ uint mp_dp4a_uu(uint,uint,uint);
#define MP_DP2A(H, S, T, A, B) \
extern "C" __device__ T mp_dp2a_##H##_##S(T,T,T); \
__device__ __forceinline__ T __dp2a_##H(T a,T b,T c){return mp_dp2a_##H##_##S(a,b,c);} \
__device__ __forceinline__ T __dp2a_##H(A a,B b,T c){ \
    return mp_dp2a_##H##_##S(__builtin_bit_cast(T,a),__builtin_bit_cast(T,b),c); \
}
MP_DP2A(lo,ss,int,short2,char4)
MP_DP2A(hi,ss,int,short2,char4)
MP_DP2A(lo,uu,uint,ushort2,uchar4)
MP_DP2A(hi,uu,uint,ushort2,uchar4)
#undef MP_DP2A
__device__ __forceinline__ int __dp4a(int a,int b,int c){return mp_dp4a_ss(a,b,c);}
__device__ __forceinline__ uint __dp4a(uint a,uint b,uint c){return mp_dp4a_uu(a,b,c);}
__device__ __forceinline__ int __dp4a(char4 a,char4 b,int c){
    return mp_dp4a_ss(__builtin_bit_cast(int,a),__builtin_bit_cast(int,b),c);
}
__device__ __forceinline__ uint __dp4a(uchar4 a,uchar4 b,uint c){
    return mp_dp4a_uu(__builtin_bit_cast(uint,a),__builtin_bit_cast(uint,b),c);
}
__device__ __forceinline__ uint atomicMin(uint* p,uint v){return __atomic_fetch_min(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ uint atomicMax(uint* p,uint v){return __atomic_fetch_max(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ unsigned long long atomicMax(unsigned long long *p,unsigned long long v){return __atomic_fetch_max(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ unsigned long long atomicMin(unsigned long long *p,unsigned long long v){return __atomic_fetch_min(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ unsigned long long atomicExch(unsigned long long *p,unsigned long long v){return __atomic_exchange_n(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ unsigned long long atomicCAS(unsigned long long *p,unsigned long long a,unsigned long long b){
    __atomic_compare_exchange_n(p,&a,b,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED); return a;
}
__device__ __forceinline__ unsigned long long atomicAdd(unsigned long long *p,unsigned long long v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ unsigned long long atomicAnd(unsigned long long *p,unsigned long long v){return __atomic_fetch_and(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ unsigned long long atomicOr(unsigned long long *p,unsigned long long v){return __atomic_fetch_or(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ unsigned long long atomicXor(unsigned long long *p,unsigned long long v){return __atomic_fetch_xor(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ uint __umulhi(uint x,uint y){return uint(((unsigned long long)x*y)>>32);}
__device__ __forceinline__ int __mulhi(int x,int y){return int(((long long)x*y)>>32);}
__device__ __forceinline__ int __mul24(int x,int y){
    int a=int(uint(x)<<8)>>8, b=int(uint(y)<<8)>>8;
    return int(uint(a)*uint(b));
}
__device__ __forceinline__ uint __umul24(uint x,uint y){return (x&0xffffffu)*(y&0xffffffu);}
__device__ __forceinline__ uint __sad(int x,int y,uint z){return z+(x>=y ? uint(x)-uint(y) : uint(y)-uint(x));}
__device__ __forceinline__ uint __usad(uint x,uint y,uint z){return z+(x>=y ? x-y : y-x);}
__device__ __forceinline__ int __hadd(int x,int y){return (x&y)+((x^y)>>1);}
__device__ __forceinline__ uint __uhadd(uint x,uint y){return (x&y)+((x^y)>>1);}
__device__ __forceinline__ int __rhadd(int x,int y){return (x|y)-((x^y)>>1);}
__device__ __forceinline__ uint __urhadd(uint x,uint y){return (x|y)-((x^y)>>1);}
__device__ __forceinline__ uint __float2uint_rn(float x){return uint(__builtin_nearbyintf(x));}
__device__ __forceinline__ uint __float2uint_rd(float x){return uint(__builtin_floorf(x));}
__device__ __forceinline__ uint __float2uint_ru(float x){return uint(__builtin_ceilf(x));}
__device__ __forceinline__ uint __float2uint_rz(float x){return uint(x);}
__device__ __forceinline__ float __int2float_rn(int x){return float(x);}
__device__ __forceinline__ float __uint2float_rn(uint x){return float(x);}
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned long long uint64_t;
__device__ __forceinline__ float __uint_as_float(uint x){return __builtin_bit_cast(float,x);}
__device__ __forceinline__ float __int_as_float(int x){return __builtin_bit_cast(float,x);}
__device__ __forceinline__ uint __float_as_uint(float x){return __builtin_bit_cast(uint,x);}
__device__ __forceinline__ int __float_as_int(float x){return __builtin_bit_cast(int,x);}
__device__ __forceinline__ float __half2float(half x){return float(x);}
__device__ __forceinline__ half __float2half(float x){return half(x);}
__device__ __forceinline__ half __float2half_rn(float x){return half(x);}
__device__ __forceinline__ bool isnan(float x){return (__float_as_uint(x)&0x7fffffffu)>0x7f800000u;}
__device__ __forceinline__ bool isinf(float x){return (__float_as_uint(x)&0x7fffffffu)==0x7f800000u;}
__device__ __forceinline__ bool signbit(float x){return __float_as_int(x)<0;}
__device__ __forceinline__ float __fsub_rn(float a,float b){return a-b;}
__device__ __forceinline__ float __fadd_rn(float a,float b){return a+b;}
__device__ __forceinline__ float __fmul_rn(float a,float b){return a*b;}
__device__ __forceinline__ float __fdiv_rn(float a,float b){return a/b;}
__device__ __forceinline__ int __float2int_rn(float x){return int(__builtin_nearbyintf(x));}
__device__ __forceinline__ int __float2int_rd(float x){return int(__builtin_floorf(x));}
__device__ __forceinline__ int __float2int_ru(float x){return int(__builtin_ceilf(x));}
__device__ __forceinline__ int __float2int_rz(float x){return int(x);}
__device__ __forceinline__ float rintf(float x){return __builtin_nearbyintf(x);}
__device__ __forceinline__ float nearbyintf(float x){return __builtin_nearbyintf(x);}
__device__ __forceinline__ float __saturatef(float x){return x>0.f?(x>1.f?1.f:x):0.f;}
extern "C" __device__ float atan2f(float,float);
extern "C" __device__ float atanf(float);
extern "C" __device__ float sinhf(float);
extern "C" __device__ float coshf(float);
extern "C" __device__ float asinhf(float);
extern "C" __device__ float acoshf(float);
extern "C" __device__ float atanhf(float);
extern "C" __device__ float expm1f(float);
extern "C" __device__ float tanf(float);
__device__ __forceinline__ float tan(float x){return tanf(x);}
__device__ __forceinline__ float atan(float x){return atanf(x);}
__device__ __forceinline__ float atan2(float x,float y){return atan2f(x,y);}
extern "C" __device__ float acosf(float);
extern "C" __device__ float asinf(float);
__device__ __forceinline__ uint atomicAdd(uint* p,uint v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ uint atomicSub(uint* p,uint v){return __atomic_fetch_add(p,0u-v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicSub(int* p,int v){return __atomic_fetch_add(p,int(0u-uint(v)),__ATOMIC_RELAXED);}
__device__ __forceinline__ uint atomicXor(uint* p,uint v){return __atomic_fetch_xor(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ uint atomicOr(uint* p,uint v){return __atomic_fetch_or(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ uint atomicAnd(uint* p,uint v){return __atomic_fetch_and(p,v,__ATOMIC_RELAXED);}
extern "C" __device__ uint mp_atomic_inc(uint*,uint);
extern "C" __device__ uint mp_atomic_dec(uint*,uint);
__device__ __forceinline__ uint atomicInc(uint* p,uint limit){return mp_atomic_inc(p,limit);}
__device__ __forceinline__ uint atomicDec(uint* p,uint limit){return mp_atomic_dec(p,limit);}
extern "C" __device__ float mp_exchange_float(float*,float);
__device__ __forceinline__ float atomicExch(float* p,float v){return mp_exchange_float(p,v);}
__device__ __forceinline__ uint atomicExch(uint* p,uint v){return __atomic_exchange_n(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ uint atomicCAS(uint* p,uint a,uint b){
    __atomic_compare_exchange_n(p,&a,b,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED);
    return a;
}
typedef long long int64_t;
typedef int int32_t;
__device__ __forceinline__ int atomicAdd(int *p,int v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ _Float16 __hmul(_Float16 a,_Float16 b){return a*b;}
__device__ __forceinline__ _Float16 atomicAdd(_Float16 *p,_Float16 v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ double atomicAdd(double *p,double v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ float atomicAdd(float *p,float v){return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);}
// A relaxed device-scoped RMW also covers each block's participants.
__device__ __forceinline__ int atomicAdd_block(int *p,int v){return atomicAdd(p,v);}
__device__ __forceinline__ uint atomicAdd_block(uint *p,uint v){return atomicAdd(p,v);}
__device__ __forceinline__ float atomicAdd_block(float *p,float v){return atomicAdd(p,v);}
__device__ __forceinline__ int atomicCAS(int *p,int a,int b){
    __atomic_compare_exchange_n(p,&a,b,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED);
    return a;
}
__device__ __forceinline__ int atomicCAS_block(int *p,int a,int b){return atomicCAS(p,a,b);}
__device__ __forceinline__ uint atomicCAS_block(uint *p,uint a,uint b){return atomicCAS(p,a,b);}
__device__ __forceinline__ int atomicExch(int *p,int v){return __atomic_exchange_n(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicMax(int *p,int v){return __atomic_fetch_max(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicMin(int *p,int v){return __atomic_fetch_min(p,v,__ATOMIC_RELAXED);}
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;
typedef signed char int8_t;
__device__ __forceinline__ int atomicAnd(int *p,int v){return __atomic_fetch_and(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicOr(int *p,int v){return __atomic_fetch_or(p,v,__ATOMIC_RELAXED);}
__device__ __forceinline__ int atomicXor(int *p,int v){return __atomic_fetch_xor(p,v,__ATOMIC_RELAXED);}
extern "C" __device__ unsigned __activemask();
extern "C" __device__ unsigned __ballot_sync(unsigned,int);
extern "C" __device__ int __all_sync(unsigned,int);
extern "C" __device__ int __any_sync(unsigned,int);
__device__ __forceinline__ int __popc(unsigned v){return __builtin_popcount(v);}
__device__ __forceinline__ int __ffs(int v){return __builtin_ffs(v);}
__device__ __forceinline__ int __clz(int v){return v?__builtin_clz(v):32;}
__device__ __forceinline__ unsigned __brev(unsigned v){return __builtin_bitreverse32(v);}
__device__ __forceinline__ int __popcll(unsigned long long v){return __builtin_popcountll(v);}
__device__ __forceinline__ int __ffsll(long long v){return __builtin_ffsll(v);}
__device__ __forceinline__ int __clzll(long long v){return v?__builtin_clzll(v):64;}
__device__ __forceinline__ unsigned long long __brevll(unsigned long long v){return __builtin_bitreverse64(v);}
// Block votes use the existing checked barrier and shared atomics.
#define MP_VOTE(name,init,op,expr) \
__device__ __forceinline__ int __syncthreads_##name(int predicate){ \
    __shared__ int result; \
    if(threadIdx.x==0 && threadIdx.y==0 && threadIdx.z==0) result=init; \
    __syncthreads(); op(&result,int(predicate!=0)); __syncthreads(); \
    int vote=result; __syncthreads(); return expr; }
MP_VOTE(and,1,atomicAnd,vote)
MP_VOTE(or,0,atomicOr,vote)
MP_VOTE(count,0,atomicAdd,vote)
#undef MP_VOTE
#define warpSize 32
namespace std {
template<class T> struct numeric_limits;
template<> struct numeric_limits<float> {
    __host__ __device__ static constexpr float max(){return __FLT_MAX__;}
    __host__ __device__ static constexpr float lowest(){return -__FLT_MAX__;}
    __host__ __device__ static constexpr float infinity(){return __builtin_inff();}
};
}
#define M_PI 3.14159265358979323846
#define INFINITY (__builtin_inff())
#define FLT_MAX (__FLT_MAX__)
#define CUDART_INF_F (__builtin_inff())
#define CUDART_NAN_F (__builtin_nanf(""))
extern "C" __device__ float fmodf(float,float);
__device__ __forceinline__ float nearbyint(float x){return nearbyintf(x);}
#define MP_SHFL(mode, type, suffix) \
extern "C" __device__ type mp_shuffle_##mode##_##suffix(unsigned,type,int,int); \
__device__ __forceinline__ type __shfl_##mode##_sync(unsigned mask,type v,int d,int w=32){ \
    return mp_shuffle_##mode##_##suffix(mask,v,d,w); }
MP_SHFL(down,float,f)
MP_SHFL(down,int,i)
MP_SHFL(up,float,f)
MP_SHFL(up,int,i)
MP_SHFL(xor,float,f)
MP_SHFL(xor,int,i)
MP_SHFL(idx,int,i)
MP_SHFL(idx,float,f)
#define MP_SHFL_WIDE(mode) \
__device__ __forceinline__ uint __shfl_##mode##_sync(uint m,uint v,int d,int w=32){ \
    return uint(mp_shuffle_##mode##_i(m,int(v),d,w)); } \
__device__ __forceinline__ unsigned long long __shfl_##mode##_sync(uint m,unsigned long long v,int d,int w=32){ \
    uint lo=__shfl_##mode##_sync(m,uint(v),d,w); \
    uint hi=__shfl_##mode##_sync(m,uint(v>>32),d,w); \
    return (static_cast<unsigned long long>(hi)<<32)|lo; }
MP_SHFL_WIDE(down)
MP_SHFL_WIDE(up)
MP_SHFL_WIDE(idx)
MP_SHFL_WIDE(xor)
#undef MP_SHFL_WIDE
#define MP_SHFL_DOUBLE(mode) \
__device__ __forceinline__ double __shfl_##mode##_sync(uint m,double v,int d,int w=32){ \
    auto u=__builtin_bit_cast(unsigned long long,v); \
    return __builtin_bit_cast(double,__shfl_##mode##_sync(m,u,d,w)); }
MP_SHFL_DOUBLE(idx)
MP_SHFL_DOUBLE(xor)
#undef MP_SHFL_DOUBLE
#define __shfl_sync __shfl_idx_sync
// CUDA cache streaming hints do not change scalar memory semantics.
__device__ __forceinline__ float __ldcs(const float* p){return *p;}
__device__ __forceinline__ void __stcs(float* p,float value){*p=value;}
namespace cooperative_groups {
struct thread_block {
    __device__ __forceinline__ unsigned thread_rank() const {
        return threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z);
    }
    __device__ __forceinline__ unsigned size() const {
        return blockDim.x*blockDim.y*blockDim.z;
    }
};
template<int N> struct thread_block_tile {
    static_assert(N==32,"Only a full warp can be tiled");
    __device__ __forceinline__ unsigned thread_rank() const {return thread_block{}.thread_rank()%N;}
    __device__ __forceinline__ unsigned size() const {return N;}
    __device__ __forceinline__ unsigned meta_group_rank() const {return thread_block{}.thread_rank()/N;}
    __device__ __forceinline__ unsigned meta_group_size() const {return thread_block{}.size()/N;}
};
template<class T> struct plus {};
__device__ __forceinline__ thread_block this_thread_block(){return {};}
template<int N> __device__ __forceinline__ thread_block_tile<N> tiled_partition(thread_block block){
    mp_assert(int(block.size()%N==0));
    return {};
}
__device__ __forceinline__ float reduce(thread_block_tile<32>,float value,plus<float>){
    value+=__shfl_xor_sync(0xffffffffu,value,16);
    value+=__shfl_xor_sync(0xffffffffu,value,8);
    value+=__shfl_xor_sync(0xffffffffu,value,4);
    value+=__shfl_xor_sync(0xffffffffu,value,2);
    return value+__shfl_xor_sync(0xffffffffu,value,1);
}
}
__device__ __forceinline__ float fabsf(float x){return __builtin_fabsf(x);}
__device__ __forceinline__ float sqrtf(float x){return __builtin_sqrtf(x);}
__device__ __forceinline__ double __fma_rn(double x,double y,double z){return __builtin_fma(x,y,z);}
__device__ __forceinline__ float fmaf(float x,float y,float z){return __builtin_fmaf(x,y,z);}
__device__ __forceinline__ float fminf(float x,float y){return __builtin_fminf(x,y);}
__device__ __forceinline__ float fmaxf(float x,float y){return __builtin_fmaxf(x,y);}
template<class T> struct __mp_double_only {};
template<> struct __mp_double_only<double> { using type = double; };
template<class T> __device__ __forceinline__ typename __mp_double_only<T>::type fmin(T x,T y){return __builtin_fmin(x,y);}
template<class T> __device__ __forceinline__ typename __mp_double_only<T>::type fmax(T x,T y){return __builtin_fmax(x,y);}
__device__ __forceinline__ float fmin(float x,float y){return fminf(x,y);}
__device__ __forceinline__ float fmax(float x,float y){return fmaxf(x,y);}
__device__ __forceinline__ double fma(double x,double y,double z){return __builtin_fma(x,y,z);}
__device__ __forceinline__ float fma(float x,float y,float z){return fmaf(x,y,z);}
__device__ __forceinline__ float expf(float x){return __builtin_expf(x);}
__device__ __forceinline__ float logf(float x){return __builtin_logf(x);}
__device__ __forceinline__ float tanhf(float x){return __builtin_tanhf(x);}
__device__ __forceinline__ float sinf(float x){return __builtin_sinf(x);}
__device__ __forceinline__ float cosf(float x){return __builtin_cosf(x);}
__device__ __forceinline__ float __expf(float x){return __builtin_expf(x);}
__device__ __forceinline__ float log10f(float x){return __builtin_log10f(x);}
__device__ __forceinline__ float powf(float a,float b){return __builtin_powf(a,b);}
__device__ __forceinline__ float ceilf(float x){return __builtin_ceilf(x);}
__device__ __forceinline__ float ceil(float x){return ceilf(x);}
__device__ __forceinline__ float roundf(float x){return __builtin_roundf(x);}
__device__ __forceinline__ float round(float x){return roundf(x);}
__device__ __forceinline__ float truncf(float x){return __builtin_truncf(x);}
__device__ __forceinline__ float trunc(float x){return truncf(x);}
__device__ __forceinline__ float exp2f(float x){return __builtin_exp2f(x);}
__device__ __forceinline__ float exp2(float x){return exp2f(x);}
__device__ __forceinline__ float log2f(float x){return __builtin_log2f(x);}
__device__ __forceinline__ float log2(float x){return log2f(x);}
__device__ __forceinline__ float floorf(float x){return __builtin_floorf(x);}
__device__ __forceinline__ float rsqrtf(float x){return 1.f/sqrtf(x);}
extern "C" __device__ float scalbnf(float,int);
__device__ __forceinline__ float __sinf(float x){return __builtin_sinf(x);}
__device__ __forceinline__ float __cosf(float x){return __builtin_cosf(x);}
__device__ __forceinline__ float __logf(float x){return __builtin_logf(x);}
__device__ __forceinline__ float __log2f(float x){return __builtin_log2f(x);}
__device__ __forceinline__ float __log10f(float x){return __builtin_log10f(x);}
extern "C" __device__ float erff(float);
extern "C" __device__ float log1pf(float);
// Device overload resolution prefers device-only functions over host/device.
// Keep exact integers out of the single-precision overloads.
template<class T, class=decltype(T{} | T{})>
__device__ __forceinline__ T min(T a,T b){return a<b?a:b;}
template<class T, class=decltype(T{} | T{})>
__device__ __forceinline__ T max(T a,T b){return a>b?a:b;}
#define MP_BINARY64_OVERLOAD(op) \
extern "C" __device__ double mp_##op##_double(double); \
template<class T> __device__ __forceinline__ typename __mp_double_only<T>::type op(T a){return mp_##op##_double(a);}
MP_BINARY64_OVERLOAD(sqrt)
MP_BINARY64_OVERLOAD(log)
MP_BINARY64_OVERLOAD(log1p)
MP_BINARY64_OVERLOAD(exp)
MP_BINARY64_OVERLOAD(tanh)
MP_BINARY64_OVERLOAD(abs)
MP_BINARY64_OVERLOAD(fabs)
MP_BINARY64_OVERLOAD(ceil)
MP_BINARY64_OVERLOAD(floor)
MP_BINARY64_OVERLOAD(trunc)
MP_BINARY64_OVERLOAD(round)
#undef MP_BINARY64_OVERLOAD
extern "C" __device__ bool mp_isinf_double(double);
template<class T, class=typename __mp_double_only<T>::type> __device__ __forceinline__ bool isinf(T x){return mp_isinf_double(x);}
extern "C" __device__ bool mp_isfinite_double(double);
template<class T, class=typename __mp_double_only<T>::type> __device__ __forceinline__ bool isfinite(T x){return mp_isfinite_double(x);}
extern "C" __device__ bool mp_isnan_double(double);
template<class T, class=typename __mp_double_only<T>::type> __device__ __forceinline__ bool isnan(T x){return mp_isnan_double(x);}

extern "C" __device__ double mp_pow_double(double,double);
template<class T> __device__ __forceinline__ typename __mp_double_only<T>::type pow(T a,T b){return mp_pow_double(a,b);}
template<class T> __device__ __forceinline__ typename __mp_double_only<T>::type min(T a,T b){return __builtin_fmin(a,b);}
template<class T> __device__ __forceinline__ typename __mp_double_only<T>::type max(T a,T b){return __builtin_fmax(a,b);}
__device__ __forceinline__ float min(float a,float b){return fminf(a,b);}
__device__ __forceinline__ float max(float a,float b){return fmaxf(a,b);}
__host__ __device__ __forceinline__ int min(int a,int b){return a<b?a:b;}
__host__ __device__ __forceinline__ int max(int a,int b){return a>b?a:b;}
__device__ __forceinline__ float abs(float x){return fabsf(x);}
__device__ __forceinline__ float fabs(float x){return fabsf(x);}
__device__ __forceinline__ float sqrt(float x){return sqrtf(x);}
__device__ __forceinline__ float exp(float x){return expf(x);}
namespace std {
using ::abs; using ::exp;
// Let Clang parse unselected extension specializations. Unresolved calls
// are rejected at lowering instead of narrowing integers or doubles.
template<class T> __device__ T abs(T);
template<class T> __device__ T exp(T);
__device__ __forceinline__ float abs(half v){return ::abs(float(v));}
__device__ __forceinline__ float exp(half v){return ::exp(float(v));}
}
__device__ __forceinline__ float log(float x){return logf(x);}
__device__ __forceinline__ float tanh(float x){return tanhf(x);}
__device__ __forceinline__ float sin(float x){return sinf(x);}
__device__ __forceinline__ float cos(float x){return cosf(x);}
extern "C" __device__ float mp_wide_sin(double);
extern "C" __device__ float mp_wide_cos(double);
__device__ __forceinline__ void sincos(double x,double *s,double *c){
    *s=mp_wide_sin(x); *c=mp_wide_cos(x);
}
__device__ __forceinline__ void sincos(float x,float *s,float *c){
    *s=__builtin_sinf(x); *c=__builtin_cosf(x);
}
extern "C" __device__ float mp_sinpi(float);
extern "C" __device__ float mp_cospi(float);
__device__ __forceinline__ void sincospif(float x,float *s,float *c){
    *s=mp_sinpi(x); *c=mp_cospi(x);
}
__device__ __forceinline__ float log1p(float x){return log1pf(x);}
__device__ __forceinline__ float erf(float x){return erff(x);}
__host__ __device__ __forceinline__ float floor(float x){return __builtin_floorf(x);}
__device__ __forceinline__ float pow(float a,float b){return powf(a,b);}
__device__ __forceinline__ float __fsqrt_rn(float x){return sqrtf(x);}
__device__ __forceinline__ float __frcp_rn(float x){return 1.f/x;}
__device__ __forceinline__ float __fdividef(float x,float y){return x/y;}
__device__ __forceinline__ float __powf(float x,float y){return powf(x,y);}
__device__ __forceinline__ float __tanf(float x){return tanf(x);}
__device__ __forceinline__ void __sincosf(float x,float *s,float *c){sincos(x,s,c);}
__device__ __forceinline__ void sincosf(float x,float *s,float *c){sincos(x,s,c);}
__device__ __forceinline__ float cospif(float x){return mp_cospi(x);}
__device__ __forceinline__ float sinpif(float x){return mp_sinpi(x);}
// Unqualified CUDA overloads must not silently narrow double arguments.
// Match only the FP32 input type, including both operands of binary calls.
template<class T> struct mp_float_only {};
template<> struct mp_float_only<float> { using type = float; };
#define MP_FLOAT_UNARY(op) \
template<class T> __device__ __forceinline__ typename mp_float_only<T>::type op(T x){return op##f(x);}
MP_FLOAT_UNARY(asin)
MP_FLOAT_UNARY(acos)
MP_FLOAT_UNARY(sinh)
MP_FLOAT_UNARY(cosh)
MP_FLOAT_UNARY(asinh)
MP_FLOAT_UNARY(acosh)
MP_FLOAT_UNARY(atanh)
MP_FLOAT_UNARY(expm1)
MP_FLOAT_UNARY(rsqrt)
MP_FLOAT_UNARY(rint)
#undef MP_FLOAT_UNARY
template<class T> __device__ __forceinline__ typename mp_float_only<T>::type fmod(T x,T y){return fmodf(x,y);}
"""


_COMPLEX = """
template<class T> struct complex;
template<> struct alignas(8) complex<float>{
    float x,y;
    __device__ complex(float a=0.f,float b=0.f):x(a),y(b){}
    __device__ float real() const{return x;}
    __device__ float imag() const{return y;}
    __device__ complex operator+(complex b) const{return {x+b.x,y+b.y};}
    __device__ complex operator-(complex b) const{return {x-b.x,y-b.y};}
    __device__ complex operator*(complex b) const{return {x*b.x-y*b.y,x*b.y+y*b.x};}
    __device__ complex& operator+=(complex b){x+=b.x;y+=b.y;return *this;}
};
__device__ inline float abs(complex<float> v){
    float hi=fmaxf(fabsf(v.x),fabsf(v.y));
    float lo=fminf(fabsf(v.x),fabsf(v.y));
    if(__builtin_isinf(hi))return hi;
    if(__builtin_isnan(v.x)||__builtin_isnan(v.y))return __builtin_nanf("");
    if(hi==0.f)return 0.f;
    float ratio=lo/hi;
    return hi*sqrtf(1.f+ratio*ratio);
}
"""

# Closed, source-local subset of the common CUDA vector math header.
_VECTOR_MATH = """
__device__ __forceinline__ float3 operator+(float3 a,float3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ __forceinline__ float3 operator-(float3 a,float3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ __forceinline__ float3 operator-(float a,float3 b){return {a-b.x,a-b.y,a-b.z};}
__device__ __forceinline__ float3 operator-(float3 a){return {-a.x,-a.y,-a.z};}
__device__ __forceinline__ float3 operator*(float3 a,float b){return {a.x*b,a.y*b,a.z*b};}
__device__ __forceinline__ float3 operator*(float b,float3 a){return a*b;}
__device__ __forceinline__ float3 operator/(float3 a,float b){return {a.x/b,a.y/b,a.z/b};}
__device__ __forceinline__ void operator/=(float3 &a,float b){a=a/b;}
__device__ __forceinline__ float length(float3 v){return sqrtf(v.x*v.x+v.y*v.y+v.z*v.z);}
__device__ __forceinline__ float3 cross(float3 a,float3 b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
__device__ __forceinline__ int3 make_int3(float3 v){return {int(v.x),int(v.y),int(v.z)};}
__device__ __forceinline__ int3 operator+(int3 a,int b){return {a.x+b,a.y+b,a.z+b};}
__device__ __forceinline__ float3 fracf(float3 a){return {a.x-floorf(a.x),a.y-floorf(a.y),a.z-floorf(a.z)};}
"""


_CU_COMPLEX = """
typedef float2 cuFloatComplex;
__device__ __forceinline__ float2 make_cuFloatComplex(float a,float b){return {a,b};}
__device__ __forceinline__ float2 cuCaddf(float2 a,float2 b){return {a.x+b.x,a.y+b.y};}
__device__ __forceinline__ float2 cuCsubf(float2 a,float2 b){return {a.x-b.x,a.y-b.y};}
__device__ __forceinline__ float2 cuCmulf(float2 a,float2 b){return {a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y};}
__device__ __forceinline__ float2 cuCdivf(float2 a,float2 b){
    float d=b.x*b.x+b.y*b.y;
    return {(a.x*b.x+a.y*b.y)/d,(a.y*b.x-a.x*b.y)/d};
}
struct alignas(16) cuDoubleComplex {double x,y;};
__device__ __forceinline__ cuDoubleComplex cuCadd(cuDoubleComplex a,cuDoubleComplex b){return {a.x+b.x,a.y+b.y};}
__device__ __forceinline__ cuDoubleComplex cuCsub(cuDoubleComplex a,cuDoubleComplex b){return {a.x-b.x,a.y-b.y};}
__device__ __forceinline__ cuDoubleComplex cuCmul(cuDoubleComplex a,cuDoubleComplex b){
    return {a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y};
}
"""


def _source(source):
    if type(source) is str and len(source)<=131072 and not source.isascii():
        source=re.sub(r'/\*[^\\#]*?\*/',lambda m:m[0].encode('ascii','ignore').decode(),source,flags=re.S)
        source=re.sub(r'//[^\\\r\n]*$',lambda m:m[0].encode('ascii','ignore').decode(),source,flags=re.M)
    require(type(source) is str and source.isascii() and len(source)<=131072 and '\0' not in source,
            'Expected a bounded ASCII translation unit')
    # Join continued function macros before validating all directives. Do
    # not allow a continuation to absorb a directive or span a comment.
    if '\\\n' in source:
        lines=[]
        for line in source.split('\n'):
            if lines and lines[-1].endswith('\\'):
                prev=lines[-1][:-1]
                require((re.match(r'[ \t]*#define [A-Za-z_]\w*\(',prev)
                         or (prev.rstrip().endswith(('*','+','-','/','=')) and
                             re.fullmatch(r'[\w. ,()\[\]*+<=>-]+',prev)))
                        and len(prev)+len(line)<=8192 and '//' not in prev
                        and '#' not in line,'Invalid macro continuation')
                lines[-1]=prev+line
            else:
                lines.append(line)
        source='\n'.join(lines)
    source=re.sub(r'^[ \t]*#[ \t]*include[ \t]*<cupy/complex\.cuh>[ \t]*$',_COMPLEX,source,flags=re.M)
    source=re.sub(r'^[ \t]*#[ \t]*include[ \t]*"(?:models/src/)?helper_math\.cuh"[ \t]*$',
                  _VECTOR_MATH,source,flags=re.M)
    source=re.sub(r'^[ \t]*#include[ \t]*<cuComplex\.h>[ \t]*$',_CU_COMPLEX,source,flags=re.M)
    # Only known declaration headers, supplied by the compiler ABI. No
    # include paths, user-controlled flags, plugins or build commands.
    source=re.sub(r'^[ \t]*#[ \t]*include[ \t]*<(?:cmath|cstdio|cstdint|stdexcept|limits|float\.h|cfloat|math_constants\.h|stdio\.h|cuda_runtime\.h|cuda_fp16\.h|cuda\.h|math\.h|stdint\.h|torch/extension\.h|cublas_v2\.h|c10/cuda/CUDAGuard\.h|ATen/cuda/CUDAContext\.h|vector|cooperative_groups\.h|cooperative_groups/reduce\.h|cupy/(?:carray|atomics)\.cuh)>[ \t]*$',
                  '',source,flags=re.M)
    source=re.sub(r'^[ \t]*#[ \t]*pragma[ \t]+unroll(?:[ \t]+[0-9]{1,4})?[ \t]*$','',source,flags=re.M)
    # Some NVCC sources label fixed-size block-local arrays extern.
    # Only fixed, positive extents are eligible. Clang still checks the
    # constant expression. Unsized extern arrays remain dynamic shared.
    source=re.sub(r'\bextern[ \t]+(?=__shared__[ \t]+(?:float|int)[ \t]+\w+\[[A-Za-z_0-9]+(?:\*[A-Za-z_0-9]+)*\][ \t]*;)',
                  '',source)
    # A literal empty payload has the same quiet NaN encoding.
    source=re.sub(r'\bnanf\([ \t]*""[ \t]*\)','__builtin_nanf("")',source)
    source=source.replace("'#'",r"'\x23'")
    # A single physical line cannot introduce a second directive.
    rest=re.sub(r'^[ \t]*#define [A-Za-z_]\w*\([A-Za-z_, ]*\) +[^#\\\r\n]+$',lambda m:m[0].replace('#','',1),source,flags=re.M)
    defined=set(re.findall(r'^[ \t]*#define ([A-Za-z_]\w*)\(',source,re.M))
    rest=re.sub(r'^[ \t]*#undef[ \t]+([A-Za-z_]\w*)[ \t]*$',
                lambda m:'' if m[1] in defined else m[0],rest,flags=re.M)
    # Empty feature switches, scalar typedefs and cast numeric constants.
    rest=re.sub(r'^[ \t]*#define[ \t]+[A-Za-z_]\w*(?:[ \t]+(?:float|half|int|\(float\)[ \t]*\(\d+\.\d+\)))?[ \t]*$','',rest,flags=re.M)
    # Constant math macros with a single arithmetic operation. Let Clang
    # preserve the original literal types, promotion and rounding.
    number=r'(?:M_PI|\d{1,16}(?:\.\d{0,16}(?:[eE][+-]?\d{1,3})?[fF]?)?)'
    rest=re.sub(r'^[ \t]*#define[ \t]+[A-Za-z_]\w*[ \t]+(?:sqrtf|expf|logf)\([ \t]*'
                +number+r'(?:[ \t]*[-+*/][ \t]*'+number+r')?[ \t]*\)[ \t]*$',
                '',rest,flags=re.M)
    # Numeric object macros and unroll hints cannot introduce file access.
    rest=re.sub(r'^[ \t]*#[ \t]*define[ \t]+[A-Za-z_]\w*[ \t]+[0-9]{1,10}[uU]?[ \t]*$','',rest,flags=re.M)
    rest=re.sub(r'^[ \t]*#define[ \t]+\w+[ \t]+\([-+]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?[fF]?\)[ \t]*$','',rest,flags=re.M)
    rest=re.sub(r'^[ \t]*#[ \t]*define[ \t]+[A-Za-z_]\w*[ \t]+(?:0[xX][0-9a-fA-F]{1,16}[uUlL]{0,3}|[-+]?\d+[eE][-+]?\d+[fF]?|[-+]?\d+\.\d*(?:[eE][-+]?\d+)?[fF]?)[ \t]*$','',rest,flags=re.M)
    # Leave branch evaluation to Clang, using the same numeric options
    # for the checked syntax tree and the generated device unit. Even
    # inactive branches still go through all the source restrictions.
    symbol=r'(?:[A-Za-z][A-Za-z_0-9]{0,62}|__CUDA_ARCH__)'
    condition=rf'(?:if|elif)[ \t]+(?:!?{symbol}|{symbol}[ \t]*(?:==|!=|>=|<=|<|>)[ \t]*-?[0-9]{{1,9}})'
    branch=rf'(?:ifn?def[ \t]+{symbol}|{condition}|else|endif)'
    rest=re.sub(rf'^[ \t]*#[ \t]*{branch}[ \t]*$', '', rest, flags=re.M)
    require(not any(s in rest for s in ('#','%:','??','_Pragma','\\\n','\\\r','__has_include')),
            'Preprocessor directives require a reviewed translation unit')
    if 'curandState' in source and 'curand_init' in source:
        from .xorwow import CUDA
        source=CUDA+re.sub(r'^[ \t]*#include[ \t]*<curand_kernel\.h>[ \t]*$', '',source,flags=re.M)
    if 'cudaTextureObject_t' in source:
        from .textures import CUDA
        source=CUDA+source
    return source


def _retain_accesses(text):
    """Promote local variables without eliminating identity stores."""
    try:
        from llvmlite import binding as llvm

        with (
            llvm.create_context() as context,
            llvm.parse_assembly(text, context=context) as module,
            llvm.create_pipeline_tuning_options() as tuning,
            llvm.create_pass_builder(None, tuning) as builder,
            llvm.create_new_module_pass_manager() as passes,
        ):
            module.verify()
            passes.add_always_inliner_pass()
            passes.add_sroa_pass()
            passes.add_simplify_cfg_pass()
            passes.run(module, builder)
            module.verify()
            return str(module)
    except (ImportError, RuntimeError) as exc:
        raise Unsupported("Cannot preserve CUDA memory operations") from exc


def _canonical_cuda_ir(text):
    """Let LLVM upgrade legacy NVVM kernel annotations before ABI inspection."""
    if '!nvvm.annotations =' not in text:
        return text
    require(len(text) <= 2**20, 'Invalid LLVM module')
    try:
        from llvmlite import binding as llvm
        with llvm.create_context() as context, llvm.parse_assembly(text, context=context) as module:
            module.verify()
            return str(module)
    except (ImportError, RuntimeError) as exc:
        raise Unsupported('Cannot normalize legacy CUDA annotations') from exc


def clang(source, *, ast=False, inline=False,standard=17, preserve=False):
    require(standard in (14,17))
    compiler=shutil.which('clang++')
    require(compiler is not None,'Install Clang with a CUDA frontend')
    flags=['--cuda-device-only' if ast=='device' else '--cuda-host-only','-Xclang','-ast-dump=json','-fsyntax-only'] if ast else [
        '--cuda-device-only','-O1','-fno-unroll-loops','-fno-vectorize','-fno-slp-vectorize',
        '-ffp-contract=off','-S','-emit-llvm','-o','-']
    prelude = _PRELUDE
    if preserve:
        flags.extend(["-Xclang", "-disable-llvm-passes"])
        prelude = prelude.replace("static unsigned read_##axis", "__forceinline__ static unsigned read_##axis")
    if inline:
        flags.extend(['-mllvm','-inline-threshold=2400'])
    cmd=[compiler,'-x','cuda',f'-std=c++{standard}','-nocudainc','-nocudalib','-nostdinc','-fno-modules',
         '-ferror-limit=3','-ftemplate-depth=64',*flags,'-']
    try:
        result=subprocess.run(cmd,input=prelude+source,capture_output=True,text=True,timeout=15,
                              env={'PATH':os.defpath,'LC_ALL':'C'})
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise Unsupported('CUDA frontend did not complete') from exc
    require(result.returncode==0,'Clang CUDA frontend: '+result.stderr[:650])
    if preserve:
        return _retain_accesses(result.stdout)
    if ast:
        return result.stdout
    text = _canonical_cuda_ir(result.stdout)
    if text.count("ptx_kernel void ") == 1 and re.search(
        r"^define [^\n]*ptx_kernel void [^\n]*\{\s*ret void\s*\}", text, re.M
    ):
        # Optimizing an in-place identity operation may erase every access.
        # Rebuild from source so normal bounds, output and alias checks run.
        # A genuinely empty kernel still fails the writable ABI check.
        return clang(source, standard=standard, preserve=True)
    # Address-taken reference arguments often leave private pointer slots.
    # Retry only those kernels with a larger device inlining budget.
    if not inline and ('alloca ptr,' in text or
            re.search(r'\bcall [^\n]*@_Z\d+',text)):
        # Ask Clang to inline plain device helper definitions on retry.
        # Only ordinary definitions are eligible, never kernel entries.
        source=re.sub(r'^([ \t]*__device__ )(?=(?:long long|float|int|void) \w+\s*\([\w\s,*]*\)\s*\{)',
                      r'\1__forceinline__ ',source,flags=re.M)
        return clang(source,inline=True,standard=standard)
    return text


@lru_cache(maxsize=16)
def _device(source):
    source=_source(source)
    try:
        return clang(source)
    except Unsupported as exc:
        # A concatenated device fragment can define its helper *after*
        # the caller. Supply only that definition's own simple prototype.
        missing=re.search(r"error: use of undeclared identifier '(\w+)'",str(exc))
        if not missing or '#' in source:
            raise
        definitions=re.findall(r'^[ \t]*(__device__\s+(?:int|float|void)\s+'+
                               re.escape(missing[1])+r'\s*\([\w \t,*]*\))\s*\{',source,re.M)
        if len(definitions)!=1:
            raise
        return clang(definitions[0]+';\n'+source)


def cuda(source, name, *, _runtime=False):
    """Compile one entry point in a trusted CUDA C++17 translation unit."""
    ir=_device(source)
    # Use Clang's declaration identities, never guess overloads from substrings.
    if type(name) is str and name.isascii() and name.isidentifier() and '@'+name+'(' not in ir:
        from .extension import functions,children
        tree=json.loads(clang(_source(source),ast='device'))
        candidates={fn['mangledName'] for fn in functions(tree)
                    if fn.get('name')==name and 'mangledName' in fn and
                    any(n['kind']=='CUDAGlobalAttr' for n in children(fn)) and
                    any(n['kind']=='CompoundStmt' for n in children(fn))}
        if not candidates and not _runtime:
            # An isolated single-type template has no LLVM entry until
            # instantiated. Device-only probes use the FP32 specialization.
            defs=[fn for fn in functions(tree) if fn.get('name')==name
                  and any(c['kind']=='CUDAGlobalAttr' for c in children(fn))]
            if len(defs)==1 and 'mangledName' not in defs[0]:
                from .raw import module
                expression=name+'<float>'
                llvm,symbols=module(source,(),(expression,))
                return from_llvm(llvm,symbols[expression])
        require(len(candidates)==1,'Unknown or overloaded CUDA kernel')
        name,=candidates
    if _runtime:
        from .raw import raw_entry
        return raw_entry(ir,name)
    return from_llvm(ir,name)


@lru_cache(maxsize=48)
def from_llvm(text, name, *, triton_warps=None, shared_bytes=0, _lifted=False, _dynamic_words=0, _tile32=()):
    """Verify LLVM IR and emit a checked Metal launch plan, without running it."""
    require(type(text) is str and len(text)<=2**20 and type(name) is str,'Invalid LLVM module')
    require(triton_warps is None or type(triton_warps) is int and triton_warps in (1,2,4,8,16,32),
            'Invalid Triton warp count')
    try:
        from llvmlite import binding as llvm
    except ImportError as exc:
        raise Unsupported('Install metalport[compiler] to enable the LLVM backend') from exc
    try:
        with llvm.create_context() as context, llvm.parse_assembly(text,context=context) as module:
            module.verify()
            plan=lower(module.get_function(name),triton_warps,shared_bytes,lifted=_lifted,dynamic_words=_dynamic_words,tile32=_tile32)
            if triton_warps is None and not shared_bytes and not _dynamic_words:
                from .specialize import nullable
                if nullable(text,name):
                    # Keep the verified all-present launch path. A direct
                    # launch with a missing buffer must prove the argument
                    # dead before any work is dispatched, as CuPy does.
                    from dataclasses import replace
                    return replace(plan,nullable_ir=text)
            return plan
    except Unsupported:
        raise
    except (RuntimeError,NameError,KeyError,ValueError,IndexError,TypeError,OverflowError) as exc:
        raise Unsupported('Unsupported or invalid LLVM program: '+str(exc)[:320]) from exc


@lru_cache(maxsize=8)
def link_device(units):
    """Resolve device symbols across separately compiled CUDA units, then inline."""
    if len(units)==1:
        return units[0]
    try:
        from llvmlite import binding as llvm
        # LLVM may link opaque pointers even when declarations disagree.
        # Only freeze immutable scalar definitions with matching const externs.
        signatures = {}
        readonly = {}
        with llvm.create_context() as context:
            for src in units:
                with llvm.parse_assembly(src, context=context) as part:
                    part.verify()
                    for symbol in (*part.functions, *part.global_variables):
                        if symbol.linkage in (llvm.Linkage.internal, llvm.Linkage.private):
                            continue
                        signature = (str(symbol.global_value_type), str(symbol.type))
                        require(signatures.setdefault(symbol.name,signature)==signature,
                                "Conflicting device symbol signature: "+symbol.name)
                        if symbol.is_global and symbol.is_declaration:
                            readonly[symbol.name] = (readonly.get(symbol.name, True) and
                                "addrspace(4) constant " in str(symbol))
        def freeze(match):
            if readonly.get(match[1]):
                return match[0].replace("externally_initialized ","")
            return match[0]
        units=[re.sub(r"^@([a-zA-Z_.$][\w.$]*) = [^\n]*?addrspace\(4\) externally_initialized constant (?:float|i32) [-+0-9.eE]+,",freeze,src,flags=re.M) for src in units]
        with llvm.create_context() as context, llvm.parse_assembly(units[0],context=context) as module:
            for unit in units[1:]:
                with llvm.parse_assembly(unit,context=context) as other:
                    other.verify()
                    module.link_in(other)
            module.verify()
            with llvm.create_pipeline_tuning_options(speed_level=1) as tuning:
                with llvm.create_pass_builder(None,tuning) as passes:
                    with passes.getModulePassManager() as manager:
                        manager.run(module,passes)
            module.verify()
            return str(module)
    except (ImportError,RuntimeError) as exc:
        raise Unsupported('LLVM device linking failed: '+str(exc)[:300]) from exc
