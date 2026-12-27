"""Jointly schedule Q5_K expansion and FP32 prompt products through partial tiles."""

from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "edge64", "edge128", "pitch128", "band128", "split128")
PITCHES = ("control", "pitch128", "stride80", "stride88", "stride96", "stride112")
HOST_CODE = r"""
        if (paired && ne00>=1024 && ne01>=512 && ne11>=512 &&
            ne00%256==0 && props_dev->max_theadgroup_memory_size >= @PITCH@*128*sizeof(ggml_fp16_t) &&
            ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)>=256) {
            ggml_metal_encoder_set_threadgroup_memory_size(enc,@PITCH@*128*sizeof(ggml_fp16_t),0);
            ggml_metal_encoder_dispatch_threadgroups(enc,(ne01+127)/128,(ne11+@N@-1)/@N@,ne12*ne13,32,8,1);
            if (std::getenv("MP_TRACE_VERIFY"))
                std::fprintf(stderr,"MP_EDGE %d %d %d\n",ne00,ne01,ne11);
            return 1;
        }
"""
TILE = """
    // Normal b13044 launches use four groups. Eight groups cooperate on
    // 128 rows. Clamp unused loads and bound both ends of the output.
    if (is_same<T1, float>::value && is_same<block_q, block_q5_K>::value &&
            mp_threads.y==8) {
        constexpr int rows=128, tokens=@N@, pitch=@PITCH@;
        int first=tgpig.x*rows, token=tgpig.y*tokens;
        @ORDER@
        const int n=min(tokens,N-token);
        const int r=min(first+int(tiitg/2),M-1);
        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(tokens,rows,static_cast<int>(dynamic_extent),
                false,true,true,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            execution_simdgroups<8>> wide;
        auto acc=wide.get_destination_cooperative_tensor<decltype(tB),decltype(tA),float>();
@UNPACK@
                auto weights=tensor(sa,dextents<int,2>(64,rows),array<int,2>({1,pitch}));
                auto inputs=tensor(ptrB+k+ulong(token)*strideB,dextents<int,2>(64,n),array<int,2>({1,strideB}));
                wide.run(inputs,weights,acc);
            }
        }
        auto output=tensor((device float *)dst+ulong(im)*N*M+ulong(token)*M+first,
                dextents<int,2>(min(rows,M-first),n),array<int,2>({1,M}));
        acc.store(output);
        return;
    }

"""
ORDER = """const uint mt=(uint(M)+rows-1)/rows;
        const uint nt=(uint(N)+tokens-1)/tokens;
        const uint span=min(4u,nt-tgpig.y/4*4);
        const ulong linear=ulong(tgpig.y%4)*mt+tgpig.x;
        first=(linear/span)*rows;
        token=(tgpig.y/4*4+linear%span)*tokens;"""


def apply(src, mode, *, large_only=False):
    if mode not in MODES + PITCHES:
        raise ValueError(mode)
    if mode == "control":
        return src

    width = 64 if mode == "edge64" else 128
    pitch = 72 if mode == "pitch128" else 64
    if mode.startswith("stride"):
        pitch = int(mode[6:])

    def subst(code):
        return code.replace("@N@", str(width)).replace("@PITCH@", str(pitch))

    s = src[MATMUL]
    marker = "    // Two adjacent Q5_K groups"
    start = s.index("        const device block_q5_K * row =", s.index(marker))
    unpack = s[start : s.index("                auto weights = tensor(", start)]
    unpack = replace_once(unpack, "(tiitg/2)*64", "(tiitg/2)*pitch")
    tile = (
        subst(TILE)
        .replace("@UNPACK@", unpack)
        .replace("@ORDER@", ORDER if mode == "band128" else "")
    )
    if mode == "split128":
        tile = tile.replace("tiitg/2", "tiitg%128").replace("tiitg%2", "tiitg/128")
    start = s.index("kernel void kernel_mul_mm_tensor(")
    end = s.index(") {", start)
    s = s[:end] + ",\n        ushort3 mp_threads [[threads_per_threadgroup]]" + s[end:]
    src[MATMUL] = replace_once(s, marker, tile + marker)
    marker = "        const size_t smem = paired ?"
    launch = subst(HOST_CODE)
    if large_only:
        # The 8-SIMD schedule amortizes its scratch footprint on large grids.
        # Skip mostly empty boundary tiles and the measured small-grid regressions.
        launch = replace_once(
            launch,
            "if (paired &&",
            """if (paired && int64_t(ne01)*ne11>=8*1024*1024 &&
            (ne11%128==0 || ne11%128>=64) && (ne01%128==0 || ne01%128>=64) &&""",
        )
    src[HOST] = replace_once(src[HOST], marker, launch + marker)
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants((*MODES, *PITCHES[2:]), HASHES, patch_sources)
