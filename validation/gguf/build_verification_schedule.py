"""Experiments in exact Q5_K verification on top of the reordered pair shader."""
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_shared_projection import HASHES
from .build_q5_lanes import patch_sources as reordered

MODES = ("control","reorder4","fixedloop","streamrow","highselect","streamcode","lowfirst","branchless")

def transform(body,mode):
    kloop="for (int i = ix; i < nb; i += 4) {"
    if mode=="fixedloop":
        # The fast loop handles two K blocks per lane. Retain a general tail.
        a=body.index(kloop)
        b=body.index("\n    }",a)+6
        inner=body[a+len(kloop):b-1]
        return body[:a]+"""int i = ix;
    for (; i+4 < nb; i += 8) {
        FOR_UNROLL (int half_block=0; half_block<2; ++half_block) {
            const int index=i+4*half_block;
"""+inner.replace("x[i]", "x[index]")+"""
        }
    }
    for (; i < nb; i += 4) {"""+inner+body[b-1:]
    if mode=="streamrow":
        return replace_once(body,"for (short row = 0; row < nr0; ++row)", "#pragma clang loop unroll(disable)\n        for (short row = 0; row < nr0; ++row)")
    if mode in ("highselect","branchless"):
        for i,v in enumerate(("yl[l+0]","yl[l+8]","yh[l+0]","yh[l+8]")):
            old=f"h & hm{i+1} ? {v} : 0.f"
            mask=f"(h & hm{i+1})"
            new=f"select(float2(0), {v}, bool2({mask} != 0))" if mode=="highselect" else f"as_type<float2>(as_type<uint2>({v}) & uint2(-int({mask} != 0)))"
            body=replace_once(body,old,new)
        return body
    if mode=="streamcode":
        return replace_once(body, "FOR_UNROLL (short l = 0; l < 8; ++l)", "#pragma clang loop unroll_count(4)\n            for (short l = 0; l < 8; ++l)")
    if mode=="lowfirst":
        a=body.index("uint8_t h = qh[l];")
        b=body.index("acc1[0] +=",a)
        c=body.index("acc2[0] +=",b)
        return body[:a]+body[b:c]+"}\n            FOR_UNROLL (short l = 0; l < 8; ++l) {\n                "+body[a:b]+body[c:]
    raise ValueError(mode)

def patch_sources(raw,mode):
    if mode not in MODES:raise ValueError(mode)
    src=reordered(raw,"control" if mode=="control" else "reorder4")
    if mode in MODES[:2]:return src
    s=src[MV]
    start=s.index("void kernel_mul_mv_q5_K_f32_reuse_impl(")
    end=s.index("\n}",start)
    src[MV]=s[:start]+transform(s[start:end],mode)+s[end:]
    return src
if __name__=="__main__":
    build_variants(MODES,HASHES,patch_sources)
