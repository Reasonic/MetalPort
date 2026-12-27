"""Retain logical reduction stripes while varying the physical SIMD group count."""
from .build_decode_rows import DEVICE,MV
from .build_moe import replace_once, build_variants
from .build_short_q6 import HASHES

MODES=("control","stripe4","stripe2","stripe1","carry1","carry2","stripeload","stripesimd")

def apply(src,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="control":return src
    s=src[MV]
    name="kernel_mul_mv_q8_0_f32_columns_sync"
    a=s.index("void "+name+"_impl(")
    b=s.index("\n}",a)
    f=s[a:b]
    groups=int(mode[-1]) if mode[-1].isdigit() else 4
    parts=4//groups
    if mode=="stripeload":
        # Keep each row's codes and scale in registers for all token columns.
        i=f.index("        FOR_UNROLL (short c",f.index("for (int ib ="))
        j=f.index("        yb +=",i)
        f=f[:i]+"""        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const half scale=ax[row][ib].d;
            char code[NQ];
            FOR_UNROLL (short i = 0; i < NQ; ++i) code[i]=ax[row][ib].qs[il*NQ+i];
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                float sumq=0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) sumq+=code[i]*yb[i+c*pitch];
                sumf[c][row]+=sumq*scale;
            }
        }
"""+f[j:]
    elif mode=="stripesimd":
        f=replace_once(f,"if (sgitg == 0) {","{")
        i=f.rindex("        FOR_UNROLL (short c")
        j=f.index("\n        }",i)+10
        f=f[:i]+"""        const short c=sgitg;
        FOR_UNROLL (short row=0; row<NR0; ++row) {
            float x=tiisg<4 ? partial[(c*NR0+row)*4+tiisg] : 0.f;
            float sum=simd_sum(x);
            if (tiisg==0) dst_f32[c*args.ne0+r0+row]=sum;
        }"""+f[j:]
    else:
        i=f.index("    float sumf[4]")
        j=f.index("    device float * dst_f32",i)
        inner=f[i:j].replace("sgitg*NQ","stripe*NQ").replace("NSG*NQ","4*NQ")
        if mode.startswith("carry"):
            inner=inner.replace("float sumf[4][NR0] = { 0.f };","").replace("sumf[c][row]", "subtotal[p][c][row]")
            inner="    float subtotal["+str(parts)+"][4][NR0] = {};\n    FOR_UNROLL (short p=0;p<"+str(parts)+";++p) {\n        const short stripe=sgitg+p*NSG;\n"+inner+"    }\n"
        else:
            inner="    for (short stripe=sgitg; stripe<4; stripe+=NSG) {\n"+inner
        tail=f[f.index("    // Each SIMD group",j):]
        end=f.index("    // Each SIMD group",j)
        tail=tail[tail.index("    FOR_UNROLL (short c"):].replace("*NSG + sgitg","*4 + stripe").replace("*NSG + tiisg","*4 + tiisg").replace("tiisg < NSG","tiisg < 4")
        if mode.startswith("carry"):
            tail="    FOR_UNROLL (short p=0;p<"+str(parts)+";++p) {\n        const short stripe=sgitg+p*NSG;\n"+tail.replace("sumf[c][row]","subtotal[p][c][row]")
        tail=tail.replace("    threadgroup_barrier","    }\n    threadgroup_barrier")
        f=f[:i]+f[j:end]+"    threadgroup float * partial=(threadgroup float *)shmem;\n"+inner+tail
        src[DEVICE]=replace_once(src[DEVICE],'suffix = "_columns_sync";',f'nsg = {groups};\n        suffix = "_columns_sync";')
    src[MV]=s[:a]+f+s[b:]
    return src
def patch_sources(raw,mode):
    from .build_engine import shared_sources
    return apply(shared_sources(raw,"q5four"),mode)
if __name__=="__main__":build_variants(MODES,HASHES,patch_sources)
