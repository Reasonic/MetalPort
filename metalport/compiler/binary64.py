"""Finite binary64 storage and arithmetic using integer Metal operations.

The runtime transports words as int64 bit views. No FP64 downcast.
Math accepts signed zero and normal finite operands. Subnormal, nonfinite
or out-of-range arithmetic signals an error and discards staged results.
"""

from .ir import _type, require
from .elementary import FUNCTIONS

ELEMENTARY = {f"mp_{op}_double":op for op in FUNCTIONS}


def needs_integer_rounding(ops):
    """Keep integral casts of double polynomials precise at truncation boundaries.

    A two-float approximation may cross a whole-number boundary. Select
    the finite integer implementation when the complete double graph
    is a straight-line polynomial in signed inputs. Signed 64-bit
    reductions also exceed the two-float conversion range, even when
    the final result is narrowed to a float.
    """
    converted = wide_input = narrowed = False
    for op in ops:
        args = list(op.operands)
        if _type(op) != "double" and not any(_type(a) == "double" for a in args):
            continue
        if op.opcode == "sitofp" and _type(args[0]) in ("i32", "i64"):
            wide_input |= _type(args[0]) == "i64"
            continue
        if op.opcode == "fptrunc" and _type(op) == "float":
            narrowed = True
        elif op.opcode == "fptosi" and _type(op) == "i32":
            converted = True
        elif op.opcode not in ("fmul", "fadd", "fsub", "fneg"):
            return False
    return converted or (wide_input and narrowed)


def validate(ops):
    # Optimizers often use float locals even when their input/output
    # template is double. Honor the emitted casts, but do not silently
    # select float-only library functions on a double round trip.
    if (any(op.opcode == "load" and _type(op) == "double" for op in ops)
            and any(op.opcode == "fptrunc" for op in ops)):
        for op in ops:
            if op.opcode == "call" and _type(op) == "float":
                require(list(op.operands)[-1].name in ("llvm.sqrt.f32","llvm.fma.f32","llvm.floor.f32","llvm.ceil.f32"),
                        "Cannot promote float math back into binary64 storage")
    for op in ops:
        args = list(op.operands)
        if _type(op) != "double" and not any(_type(x) == "double" for x in args):
            continue
        require(
            op.opcode
            in ("load", "store", "phi", "select", "fmul", "fadd", "fsub", "fneg")
            or op.opcode in ("fcmp", "fdiv")
            or op.opcode=="atomicrmw" and "atomicrmw fadd ptr " in str(op)
            or op.opcode=="bitcast" and {_type(op),_type(args[0])}=={"double","i64"}
            or op.opcode == "fpext"
            and _type(args[0]) == "float"
            or op.opcode == "fptosi"
            and _type(op) == "i32"
            or op.opcode == "fptoui" and _type(op) in ("i32","i64")
            or op.opcode == "fptosi" and _type(op) == "i64"
            or op.opcode == "fptrunc"
            and _type(op) == "float"
            or op.opcode == "sitofp" and _type(args[0]) in ("i32","i64")
            or op.opcode == "uitofp" and _type(args[0]) in ("i1","i8","i16","i32","i64")
            or op.opcode == "call"
            and args[-1].name in ("llvm.fma.f64", "llvm.minnum.f64", "llvm.maxnum.f64", "mp_sqrt_double", "mp_mul_up_double", *ELEMENTARY),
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
inline ulong mp_pack(mp_d a,device atomic_uint* errors,bool upward=false){
    ulong sign=ulong(a.neg)<<63;
    if(!a.hi)return sign;
    ulong m=a.hi>>10,rem=a.hi&1023ul;
    if(upward ? (!a.neg && (rem || a.lo)) : (rem>512ul || (rem==512ul && ((m&1ul)||a.lo))))m++;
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
    uint frac=bits&0x7fffffu;
    if(exp==255u)return sign|0x7ff0000000000000ul|(ulong(frac)<<29)|(frac?1ul<<51:0ul);
    if(!exp){
        uint k=31u-clz(frac);
        return sign|(ulong(874u+k)<<52)|(ulong(frac^(1u<<k))<<(52u-k));
    }
    return sign|(ulong(exp+896u)<<52)|(ulong(frac)<<29);
}
inline float mp_narrow(ulong bits,device atomic_uint* errors){
    uint sign=uint(bits>>63)<<31,exp=uint(bits>>52)&2047u;
    ulong frac=bits&0xffffffffffffful;
    if(exp==2047u)return as_type<float>(sign|0x7f800000u|(frac?0x400000u|uint(frac>>29):0u));
    if(exp<873u)return as_type<float>(sign);
    if(exp>1150u)return as_type<float>(sign|0x7f800000u);
    // Shift the significand once, including the extra bits for subnormals.
    // A rounded carry advances the exponent (including overflow to infinity).
    uint shift=29u+uint(max(0,897-int(exp)));
    ulong sig=frac|(1ul<<52),q=sig>>shift;
    ulong rest=sig-(q<<shift),mid=1ul<<(shift-1);
    if(rest>mid || (rest==mid && (q&1ul)))q++;
    return as_type<float>(sign|((uint(max(0,int(exp)-897))<<23)+uint(q)));
}
// Process two bits of the radicand per digit. The exact remainder
// distinguishes the two adjacent roots without floating-point rounding.
inline ulong mp_sqrt64(ulong value,device atomic_uint* errors){
    mp_d a=mp_unpack(value,errors);
    if(!a.hi)return value;
    if(a.neg){fail(128u);return 0ul;}
    int odd=a.e&1, e=(a.e-odd)/2;
    ulong m=(a.hi>>10)<<odd;
    ulong root=0,rest=0;
    for(int i=52;i>=0;--i){
        ulong pair=i>=26 ? ((m>>(2*(i-26)))&3ul) : 0ul;
        rest=(rest<<2)|pair;
        ulong trial=(root<<2)|1ul;
        root<<=1;
        if(rest>=trial){rest-=trial;root++;}
    }
    if(rest>root)root++;
    if(root==(1ul<<53)){root>>=1;e++;}
    return (ulong(e+1023)<<52)|(root&0xffffffffffffful);
}
inline ulong mp_intdouble(ulong v,bool signed_input,device atomic_uint* errors){
    if(!v)return 0ul;
    bool neg=signed_input && bool(v>>63);
    ulong mag=neg ? 0ul-v : v;
    int e=63-int(clz(mag));
    ulong hi=e==63 ? mag>>1 : mag<<(62-e);
    ulong lo=e==63 ? mag<<63 : 0ul;
    return mp_pack(mp_d{hi,lo,e,neg},errors);
}
inline ulong mp_trunc64(ulong bits,bool signed_output,int width,device atomic_uint* errors){
    mp_d a=mp_unpack(bits,errors);
    if(a.e<0)return 0ul;
    if(a.e>=width || (!signed_output && a.neg)){fail(4u);return 0ul;}
    ulong mag=a.e==63 ? a.hi<<1 : a.hi>>(62-a.e);
    if(signed_output && mag>(1ul<<63)-1ul+ulong(a.neg))fail(4u);
    return a.neg ? 0ul-mag : mag;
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
