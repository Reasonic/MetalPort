"""Read independent sparse keys in flight without changing either reduction order."""
from .build_prefill import VEC
from .build_short_q6 import HASHES
from .build_moe import build_variants,replace_once

MODES=("control","keypair","keyquad","valuepair","valuequad","headpair","headquad","nextindex","eager")

def group(body,which,width):
    # Gather complete groups first. The existing scalar loop handles an incomplete
    # final group, including unpadded cache sizes and negative finite biases.
    start=body.rindex("#pragma unroll 4",0,body.index(f"simd_shuffle({which}pos, col)"))
    end=body.index("\n                    }",start)+len("\n                    }")
    old=body[start:end]
    src=old[old.index("const uint pos"):old.index("const float4 a")]
    src=src.replace(f"simd_shuffle({which}pos, col)",f"simd_shuffle({which}pos, ushort(j+t))")
    if which=="k":
        work=f"""float{width} dots;
                            FOR_UNROLL (short t=0;t<{width};++t) {{
                                dots[t]=dot(float4(lo[t]),float4(query[h][0]))+
                                        dot(float4(hi[t]),float4(query[h][1]));
                            }}
                            const float{width} sums=simd_sum(dots);
                            FOR_UNROLL (short t=0;t<{width};++t) {{
                                if (j+t==tiisg) score[h]=sums[t];
                            }}"""
    else:
        work=f"""FOR_UNROLL (short t=0;t<{width};++t) {{
                                const float w=simd_shuffle(prob[h],ushort(j+t));
                                values[h][0]+=float4(lo[t])*w;
                                values[h][1]+=float4(hi[t])*w;
                            }}"""
    new=f"""{{
                    short j=0;
                    for (; j+{width}<=count; j+={width}) {{
                        half4 lo[{width}],hi[{width}];
                        FOR_UNROLL (short t=0;t<{width};++t) {{
                            {src}lo[t]=src[0]; hi[t]=src[32];
                            }}
                        }}
                        FOR_UNROLL (short h=0;h<Q;++h) {{
                            {work}
                        }}
                    }}
                    """+old.replace("short col = 0","short col = j")+"\n                    }"
    return body[:start]+new+body[end:]

def transform(body,mode):
    width=2 if mode.endswith("pair") else 4
    if mode.startswith(("key","value")):return group(body,mode[0],width)
    if mode.startswith("head"):
        start=body.rindex("FOR_UNROLL",0,body.index("const float sum = simd_sum(dot"))
        end=body.index("\n                            }",start)+len("\n                            }")
        return body[:start]+f"""FOR_UNROLL (short h=0;h<Q;h+={width}) {{
                                float{width} dots;
                                FOR_UNROLL (short t=0;t<{width};++t)
                                    dots[t]=dot(a,float4(query[h+t][0]))+
                                            dot(b,float4(query[h+t][1]));
                                const float{width} sums=simd_sum(dots);
                                FOR_UNROLL (short t=0;t<{width};++t)
                                    if (col==tiisg) score[h+t]=sums[t];
                            }}"""+body[end:]
    if mode=="nextindex":
        loop="for (int block = sgitg*32;"
        body=replace_once(body,loop,"int next_entry=sgitg*32 < args.ne11 ? pidx[sgitg*32+tiisg] : -1;\n                "+loop)
        return replace_once(body,"const int entry = pidx[block + tiisg];","""const int entry=next_entry;
                    next_entry=block+NSG*32 < args.ne11 ? pidx[block+NSG*32+tiisg] : -1;""")
    if mode=="eager":
        # Delay the empty-block decision until the bias and offset have issued.
        body=replace_once(body,"if (count == 0) break;","")
        return replace_once(body,"if (simd_max(bias) <= -MAXHALF) continue;","""const float max_bias=simd_max(bias);
                    if (count==0) break;
                    if (max_bias<=-MAXHALF) continue;""")
    raise ValueError(mode)

def apply(src,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="control":return src
    s=src[VEC]
    i=s.index("// One sparse mask row")
    j=s.index("// Reuse the same slots",i)
    src[VEC]=s[:i]+transform(s[i:j],mode)+s[j:]
    return src

def patch_sources(raw,mode):
    from .build_engine import shared_sources
    return apply(shared_sources(raw,"q5four"),mode)
if __name__=="__main__":build_variants(MODES,HASHES,patch_sources)
