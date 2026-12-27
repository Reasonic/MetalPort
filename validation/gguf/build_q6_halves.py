"""Use both halves of a SIMD group for single-block Q6_K verification."""
from .build_decode_rows import DEVICE,MV
from .build_short_q6 import HASHES
from .build_moe import build_variants,replace_once
from .build_verify_routes import MV_PIPELINE

MODES=("control","halves1","halves2","halves4","neighbors2","neighbors4","halves2x4","halves2x1")

def apply(src,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="control":return src
    side=mode.startswith("neighbors")
    name=mode.split("x")
    rows=int(name[0][-1])
    groups=int(name[1]) if len(name)>1 else 2
    s=src[MV]
    base="kernel_mul_mv_q6_K_f32_tokens"
    a=s.rindex("template<",0,s.index("void "+base+"_impl("))
    b=s.index("\n}",s.index(f'[[host_name("{base}")]]'))+2
    f=s[a:b]
    i=f.index("    if (args.mp_draft_rows > 0)")
    j=f.index("    "+base+"_impl",i)
    f=f[:i]+f[j:]
    f=f.replace(base,base+"_halves")
    f=replace_once(f,"<N_R0_Q6_K,",f"<{rows},")
    f=replace_once(f,"const int first_row = (r0 * NSG + sgitg) * nr0;",
        f"""const ushort side = {"tiisg%2" if side else "tiisg/16"};
    const int base_row = (r0 * NSG + sgitg) * (2*nr0);
    const int first_row = base_row + side*nr0;""")
    if not side:f=replace_once(f,"const short tid = tiisg/2;","const short tid = tiisg%16;")
    f=replace_once(f,"const short ix  = tiisg%2;","const short ix  = 0;")
    # Original lanes 1,3,... had no second block. Put each row back in lanes 0,2,...
    # and restore positive zero on the inactive lanes before each SIMD reduction.
    a=f.index("        const float4 total = simd_sum(sumf[row]);")
    b=f.index("\n    }",a)
    f=f[:a]+f"""        const ushort source = {"tiisg - tiisg%2" if side else "tiisg/2"};
        const float4 low = simd_shuffle(sumf[row], source);
        const float4 high = simd_shuffle(sumf[row], ushort(source + {1 if side else 16}));
        const float4 sum0 = simd_sum(tiisg%2 ? float4(0.f) : low);
        const float4 sum1 = simd_sum(tiisg%2 ? float4(0.f) : high);
        if (tiisg == 0) {{
            FOR_UNROLL (short c = 0; c < 4; ++c) {{
                dst_f32[base_row + row + c*args.ne0] = sum0[c];
                dst_f32[base_row + nr0 + row + c*args.ne0] = sum1[c];
            }}
        }}"""+f[b:]
    src[MV]=s[:s.index("\n}",s.index(f'[[host_name("{base}")]]'))+2]+"\n"+f+s[s.index("\n}",s.index(f'[[host_name("{base}")]]'))+2:]
    src[DEVICE]=replace_once(src[DEVICE],MV_PIPELINE,f"""
    if (verify_width == ne11 && (ne11 == 4 || ne11 == 8) && op->op == GGML_OP_MUL_MAT &&
        tsrc0 == GGML_TYPE_Q6_K && tsrc1 == GGML_TYPE_F32 && ne00 == 256 &&
        ne01 >= 256 && ne01 <= 1048576 && ne01 % {2*rows*groups} == 0 &&
        ne12 == 1 && ne13 == 1 && nr1 == 4 && strcmp(suffix,"_tokens") == 0 &&
        ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] % sizeof(float) == 0) {{
        nr0 = {rows*2};
        nsg = {groups};
        suffix = "_tokens_halves";
    }}
"""+MV_PIPELINE)
    return src

def patch_sources(raw,mode):
    from .build_engine import shared_sources
    return apply(shared_sources(raw,"q5four"),mode)
if __name__=="__main__":
    build_variants(MODES,HASHES,patch_sources)
