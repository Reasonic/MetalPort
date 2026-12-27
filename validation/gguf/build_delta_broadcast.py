"""Stage time-varying gates across SIMD lanes in a recurrent state update."""
from .build_prefill_v2 import DELTA
from .build_moe import build_variants,replace_once
from .build_short_q6 import HASHES

MODES=("control","gates32","values32","both32","store4","storelane","pipelinedgate","parallelrows")

def transform(loop,mode):
    if mode in ("gates32","values32","both32"):
        # Each lane can own one future step. Workgroup dimensions and the
        # within-step recurrence, dot products and final state are unchanged.
        x="        for (int t = 0; t < args.ne22; ++t) {"
        prefix="""        for (int start=0;start<args.ne22;start+=32) {
            const int index=min(start+int(tx),int(args.ne22)-1);
"""
        if mode!="values32":
            prefix+="""            const uint lane=base+index*args.ne21;
            const float2 params=float2(exp(((device const float *)g)[lane]),((device const float *)b)[lane]);
"""
            a=loop.index("            const uint p")
            b=loop.index("            const float4 kt",a)
            loop=loop[:a]+"""            const float2 current=simd_shuffle(params,ushort(t-start));
            const float decay=current.x;
            const float beta=current.y;
"""+loop[b:]
        if mode!="gates32":
            prefix+="""            const float4 value=*(device const packed_float4 *)(val+index*args.ns22);
"""
            loop=replace_once(loop,"val[t*args.ns22 + r]","simd_shuffle(value[r],ushort(t-start))")
        return replace_once(loop,x,prefix+"""            for (int t=start;t<min(start+32,int(args.ne22));++t) {""")+"        }\n"
    if mode=="pipelinedgate":
        return replace_once(loop,"""        for (int t = 0; t < args.ne22; ++t) {
            const uint p = base + t*args.ne21;
            const float decay = exp(((device const float *)g)[p]);
            const float beta = ((device const float *)b)[p];""","""        float next_decay=exp(((device const float *)g)[base]);
        float next_beta=((device const float *)b)[base];
        for (int t=0;t<args.ne22;++t) {
            const float decay=next_decay;
            const float beta=next_beta;
            if (t+1<args.ne22) {
                const uint p=base+(t+1)*args.ne21;
                next_decay=exp(((device const float *)g)[p]);
                next_beta=((device const float *)b)[p];
            }""")
    if mode=="parallelrows":
        i=loop.index("            FOR_UNROLL (short r")
        return loop[:i]+"""            float4 projections={};
            FOR_UNROLL (short r=0;r<rows;++r) {
                acc[r]*=decay;
                FOR_UNROLL (short j=0;j<4;++j) projections[r]+=acc[r][j]*kt[j];
            }
            const float4 delta=(*(device const packed_float4 *)(val+t*args.ns22)-simd_sum(projections))*beta;
            float4 scores={};
            FOR_UNROLL (short r=0;r<rows;++r) {
                acc[r]+=kt*delta[r];
                FOR_UNROLL (short j=0;j<4;++j) scores[r]+=acc[r][j]*qt[j];
            }
            scores=simd_sum(scores);
            if (tx==0) *(device packed_float4 *)(y+t*args.ne21*S_v)=scores*scale;
        }
"""
    if mode=="store4":
        i=loop.index("            FOR_UNROLL (short r")
        loop=loop[:i]+"            float4 result;\n"+loop[i:]
        return replace_once(loop,"""                if (tx == 0) y[t*args.ne21*S_v + r] = score*scale;
            }""","""                result[r]=score*scale;
            }
            if (tx==0) *(device packed_float4 *)(y+t*args.ne21*S_v)=result;""")
    if mode=="storelane":return replace_once(loop,"if (tx == 0) y[","if (tx == r) y[")
    raise ValueError(mode)

def apply(src,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="control":return src
    s=src[DELTA]
    a=s.index("        for (int t = 0; t < args.ne22; ++t) {")
    b=s.index("        if (FC_gated_delta_net_rep && args.keep)",a)
    src[DELTA]=s[:a]+transform(s[a:b],mode)+s[b:]
    return src

def patch_sources(raw,mode):
    from .build_engine import shared_sources
    return apply(shared_sources(raw,"q5four"),mode)
if __name__=="__main__":build_variants(MODES,HASHES,patch_sources)
