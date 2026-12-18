"""Finite, normal binary64 functions built from the checked integer operations.

Reduce exp to [-ln(2)/2,ln(2)/2] and log to the atanh series on
[-0.172,0.172]. Coefficients are rational numbers rounded once on the
host. These are approximations, not correctly rounded CUDA libdevice.
"""

import math
import struct

FUNCTIONS = (
    "exp",
    "log",
    "log1p",
    "tanh",
    "pow",
    "fabs",
    "abs",
    "ceil",
    "floor",
    "trunc",
    "round",
    "isinf",
    "isfinite",
    "isnan",
)


def _word(x):
    return f"0x{struct.unpack('Q', struct.pack('d', x))[0]:016x}ul"


def _constants():
    def table(name, xs):
        return "constant ulong " + name + "[]={" + ",".join(map(_word, xs)) + "};\n"

    return table("mp_inv_fact", (1 / math.factorial(i) for i in range(1, 16))) + table(
        "mp_inv_odd", (1 / (2 * i + 1) for i in range(11))
    )


SOURCE = (
    _constants()
    + r"""
inline ulong mp_sum64(ulong x,ulong y,device atomic_uint* errors){
    return mp_pack(mp_combine(mp_unpack(x,errors),mp_unpack(y,errors)),errors);
}
inline ulong mp_mul64(ulong x,ulong y,device atomic_uint* errors){
    return mp_pack(mp_product(mp_unpack(x,errors),mp_unpack(y,errors)),errors);
}
inline ulong mp_madd64(ulong x,ulong y,ulong z,device atomic_uint* errors){
    return mp_pack(mp_combine(mp_product(mp_unpack(x,errors),mp_unpack(y,errors)),mp_unpack(z,errors)),errors);
}
constant ulong mp_sign=1ul<<63;
constant ulong mp_one=0x3ff0000000000000ul;
constant ulong mp_ln2=0x3fe62e42fefa39eful;
inline ulong mp_expm1_small(ulong r,device atomic_uint* errors){
    ulong v=mp_inv_fact[14];
    for(int i=13;i>=0;i--)v=mp_madd64(v,r,mp_inv_fact[i],errors);
    return mp_mul64(v,r,errors);
}
inline ulong mp_exp64(ulong x,device atomic_uint* errors){
    mp_d a=mp_unpack(x,errors);
    if(a.e < -55)return mp_one;
    if(a.e >= 10){fail(128u);return 0ul;}
    ulong half_signed=(x&mp_sign)|0x3fe0000000000000ul;
    ulong n=mp_sum64(mp_div64(x,mp_ln2,errors),half_signed,errors);
    int k=int(mp_trunc32(n,errors));
    ulong neg_k=mp_i32double(uint(-k));
    // Split ln(2) to avoid multiplying a rounded constant by a large exponent.
    ulong r=mp_madd64(neg_k,0x3fe62e42fee00000ul,x,errors);
    r=mp_madd64(neg_k,0x3dea39ef35793c76ul,r,errors);
    mp_d y=mp_unpack(mp_sum64(mp_one,mp_expm1_small(r,errors),errors),errors);
    y.e+=k;
    return mp_pack(y,errors);
}
inline ulong mp_log_series(ulong u,device atomic_uint* errors){
    ulong square=mp_mul64(u,u,errors);
    ulong acc=mp_inv_odd[10];
    for(int i=9;i>=0;i--)acc=mp_madd64(acc,square,mp_inv_odd[i],errors);
    return mp_mul64(mp_sum64(u,u,errors),acc,errors);
}
inline ulong mp_log64(ulong x,device atomic_uint* errors){
    mp_d a=mp_unpack(x,errors);
    if(!a.hi || a.neg){fail(128u);return 0ul;}
    ulong m=mp_one|(x&0xffffffffffffful);
    int k=a.e;
    if(m>0x3ff6a09e667f3bcdul){m-=1ul<<52;k++;}
    ulong u=mp_div64(mp_sum64(m,mp_one|mp_sign,errors),mp_sum64(m,mp_one,errors),errors);
    return mp_madd64(mp_i32double(uint(k)),mp_ln2,mp_log_series(u,errors),errors);
}
inline ulong mp_log1p64(ulong x,device atomic_uint* errors){
    mp_d a=mp_unpack(x,errors);
    if(a.e < -54)return x;
    if(a.e < -2){
        ulong u=mp_div64(x,mp_sum64(0x4000000000000000ul,x,errors),errors);
        return mp_log_series(u,errors);
    }
    return mp_log64(mp_sum64(mp_one,x,errors),errors);
}
inline ulong mp_tanh64(ulong x,device atomic_uint* errors){
    mp_d a=mp_unpack(x,errors);
    if(a.e < -28)return x;
    ulong sign=x&mp_sign;
    if(a.e>=5)return sign|mp_one;
    ulong twice=(x&~mp_sign)+(1ul<<52);
    ulong num=a.e < -3 ? mp_expm1_small(twice,errors) : mp_sum64(mp_exp64(twice,errors),mp_one|mp_sign,errors);
    return sign|mp_div64(num,mp_sum64(num,0x4000000000000000ul,errors),errors);
}
inline ulong mp_pow64(ulong x,ulong y,device atomic_uint* errors){
    mp_d a=mp_unpack(x,errors),b=mp_unpack(y,errors);
    if(!b.hi || x==mp_one)return mp_one;
    if(!a.hi && b.neg){fail(128u);return 0ul;}
    ulong sign=0ul;
    if(a.neg && b.e<=52){
        ulong mask=b.e<0 ? 0ul : (1ul<<(62-b.e))-1ul;
        if(b.e<0 || (b.hi&mask)){
            if(!a.hi)return 0ul;
            fail(128u);return 0ul;
        }
        sign=((b.hi>>(62-b.e))&1ul)<<63;
    }
    if(!a.hi)return sign;
    if(y==mp_one)return x;
    if(y==0x4000000000000000ul)return mp_mul64(x,x,errors);
    if(y==0x3fe0000000000000ul)return mp_sqrt64(x,errors);
    if(b.e < -66 || (x&~mp_sign)==mp_one)return sign|mp_one;
    return sign|mp_exp64(mp_mul64(y,mp_log64(x&~mp_sign,errors),errors),errors);
}
// Round the significand directly. Retain -0 for negative inputs rounded to zero.
inline ulong mp_round_mode64(ulong x,uint mode,device atomic_uint* errors) {
    mp_d a=mp_unpack(x,errors);
    if(!a.hi || a.e>=52)return x;
    bool up=mode==1u ? !a.neg : mode==2u && a.neg;
    if(a.e<0)return (x&(1ul<<63)) | ((up || (mode==3u && a.e==-1)) ? 0x3ff0000000000000ul : 0ul);
    ulong step=1ul<<uint(52-a.e);
    ulong frac=x&(step-1ul);
    if(mode==3u)up=frac>=(step>>1);
    return (x-frac)+((frac && up) ? step : 0ul);
}
inline ulong mp_trunc64(ulong x,device atomic_uint* e){return mp_round_mode64(x,0u,e);}
inline ulong mp_ceil64(ulong x,device atomic_uint* e){return mp_round_mode64(x,1u,e);}
inline ulong mp_floor64(ulong x,device atomic_uint* e){return mp_round_mode64(x,2u,e);}
inline ulong mp_round64(ulong x,device atomic_uint* e){return mp_round_mode64(x,3u,e);}
inline ulong mp_abs64(ulong x,device atomic_uint* errors){
    mp_unpack(x,errors);
    return x&~mp_sign;
}
"""
)
