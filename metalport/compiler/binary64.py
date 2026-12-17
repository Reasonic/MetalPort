"""Finite binary64 storage and arithmetic using integer Metal operations.

The runtime transports words as int64 bit views. No FP64 downcast.
Math accepts signed zero and normal finite operands. Subnormal, nonfinite
or out-of-range arithmetic signals an error and discards staged results.
"""

from .ir import _type, require


def validate(ops):
    # The freestanding CUDA header provides some math functions only
    # for float. C++ can silently narrow an unsupported double overload
    # and promote the result again. Keep storage arithmetic separate
    # from the mixed-precision path until those overloads are available.
    if any(op.opcode == "load" and _type(op) == "double" for op in ops):
        require(
            not any(op.opcode == "fpext" and _type(op) == "double" for op in ops),
            "Cannot promote float math back into binary64 storage",
        )
    for op in ops:
        args = list(op.operands)
        if _type(op) != "double" and not any(_type(x) == "double" for x in args):
            continue
        require(
            op.opcode
            in ("load", "store", "phi", "select", "fmul", "fadd", "fsub", "fneg")
            or op.opcode in ("fcmp", "fdiv")
            or op.opcode == "fpext"
            and _type(args[0]) == "float"
            or op.opcode == "fptosi"
            and _type(op) == "i32"
            or op.opcode == "fptrunc"
            and _type(op) == "float"
            or op.opcode == "sitofp"
            and _type(args[0]) == "i32"
            or op.opcode == "call"
            and args[-1].name == "llvm.fma.f64",
            "Unsupported binary64 storage operation",
        )


# A normalized (hi,lo) has the leading bit at position 126. An exact
# product occupies at most 106 bits. Addition aligns with a sticky bit,
# leaving enough room for cancellation before rounding once to 53 bits.
SOURCE = r"""
struct mp_d { ulong hi,lo; int e; bool neg; };
inline mp_d mp_unpack(ulong x,device atomic_uint* errors) {
    int e=int((x>>52)&2047ul);
    ulong m=x&0xffffffffffffful;
    if(e==2047 || (!e && m))fail(128u);
    return mp_d{e ? ((m|(1ul<<52))<<10) : 0ul,0ul,e-1023,bool(x>>63)};
}
inline mp_d mp_product(mp_d a,mp_d b) {
    ulong x=a.hi>>10,y=b.hi>>10;
    ulong l=ulong(uint(x))*ulong(uint(y));
    ulong cross=(x>>32)*ulong(uint(y))+(y>>32)*ulong(uint(x));
    ulong lo=l+(cross<<32);
    ulong hi=(x>>32)*(y>>32)+(cross>>32)+ulong(lo<l);
    uint shift=(hi&(1ul<<41)) ? 21u : 22u;
    return mp_d{(hi<<shift)|(lo>>(64-shift)),lo<<shift,a.e+b.e+int(shift==21u),a.neg!=b.neg};
}
inline mp_d mp_combine(mp_d a,mp_d b) {
    if(a.hi==0ul){if(b.hi==0ul)b.neg=a.neg && b.neg;return b;}
    if(b.hi==0ul)return a;
    if(a.e<b.e || (a.e==b.e && (a.hi<b.hi || (a.hi==b.hi && a.lo<b.lo)))){
        mp_d t=a;a=b;b=t;
    }
    uint n=uint(a.e-b.e);
    if(n>=128u){b.hi=0;b.lo=1;}
    else if(n>=64u){
        uint s=n-64u;
        bool lost=b.lo!=0ul || (b.hi&((1ul<<s)-1ul))!=0ul;
        b.lo=(b.hi>>s)|ulong(lost);b.hi=0;
    } else if(n>0u){
        bool lost=(b.lo&((1ul<<n)-1ul))!=0ul;
        b.lo=(b.lo>>n)|(b.hi<<(64-n))|ulong(lost);b.hi>>=n;
    }
    if(a.neg==b.neg){
        a.lo+=b.lo;a.hi+=b.hi+ulong(a.lo<b.lo);
        if(a.hi>>63){
            a.e++;a.lo=(a.hi<<63)|(a.lo>>1)|(a.lo&1ul);a.hi>>=1;
        }
    } else {
        a.hi-=b.hi+ulong(a.lo<b.lo);a.lo-=b.lo;
        if(!(a.hi|a.lo)){a.neg=false;return a;}
        for(int j=0;j<127 && !(a.hi&(1ul<<62));j++){
            a.hi=(a.hi<<1)|(a.lo>>63);a.lo<<=1;a.e--;
        }
    }
    return a;
}
inline ulong mp_pack(mp_d a,device atomic_uint* errors){
    ulong sign=ulong(a.neg)<<63;
    if(!a.hi)return sign;
    ulong m=a.hi>>10,rem=a.hi&1023ul;
    if(rem>512ul || (rem==512ul && ((m&1ul)||a.lo)))m++;
    if(m==(1ul<<53)){m>>=1;a.e++;}
    if(a.e < -1022 || a.e>1023){fail(128u);return 0ul;}
    return sign|(ulong(a.e+1023)<<52)|(m&0xffffffffffffful);
}
inline ulong mp_div64(ulong a,ulong b,device atomic_uint* errors){
    mp_d x=mp_unpack(a,errors),y=mp_unpack(b,errors);
    ulong sign=(a^b)&(1ul<<63);
    if(!y.hi){fail(128u);return 0ul;}
    if(!x.hi)return sign;
    int e=x.e-y.e;
    ulong r=x.hi>>10,d=y.hi>>10,q=0;
    if(r<d){e--;r<<=1;}
    for(int j=0;j<53;j++){
        q<<=1;
        if(r>=d){q++;r-=d;}
        r<<=1;
    }
    if(r>d || (r==d && (q&1ul)))q++;
    if(q==(1ul<<53)){q>>=1;e++;}
    if(e < -1022 || e>1023){fail(128u);return 0ul;}
    return sign|(ulong(e+1023)<<52)|(q&0xffffffffffffful);
}
inline ulong mp_promote(float x,device atomic_uint* errors){
    uint bits=as_type<uint>(x),exp=(bits>>23)&255u;
    ulong sign=ulong(bits>>31)<<63;
    if(!(bits<<1))return sign;
    if(!exp || exp==255u){fail(128u);return 0ul;}
    return sign|(ulong(exp+896u)<<52)|(ulong(bits&0x7fffffu)<<29);
}
inline float mp_narrow(ulong bits,device atomic_uint* errors){
    mp_d a=mp_unpack(bits,errors);
    uint sign=uint(a.neg)<<31;
    if(!a.hi)return as_type<float>(sign);
    uint m=uint(a.hi>>39);
    ulong rem=a.hi&((1ul<<39)-1ul),mid=1ul<<38;
    if(rem>mid || (rem==mid && (m&1u)))m++;
    if(m==(1u<<24)){a.e++;m>>=1;}
    if(a.e < -126 || a.e>127){fail(128u);return 0.f;}
    return as_type<float>(sign|(uint(a.e+127)<<23)|(m&0x7fffffu));
}
inline uint mp_trunc32(ulong bits,device atomic_uint* errors){
    mp_d a=mp_unpack(bits,errors);
    if(a.e<0)return 0u;
    if(a.e>31){fail(4u);return 0u;}
    uint m=uint(a.hi>>(62-a.e));
    if(m>0x7fffffffu+uint(a.neg))fail(4u);
    return a.neg ? 0u-m : m;
}
inline ulong mp_order64(ulong x,device atomic_uint* errors){
    mp_d a=mp_unpack(x,errors);
    return !a.hi ? (1ul<<63) : a.neg ? ~x : x|(1ul<<63);
}
inline ulong mp_i32double(uint x){
    if(!x)return 0ul;
    bool neg=int(x)<0;
    uint mag=neg ? 0u-x : x;
    int e=31-int(clz(mag));
    return (ulong(neg)<<63)|(ulong(1023+e)<<52)|((ulong(mag)<<(52-e))&0xffffffffffffful);
}
"""
