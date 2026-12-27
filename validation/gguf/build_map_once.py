"""Reuse the histogram atomic's old value as each compact MoE route's local rank."""

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "mapOnce")
MAP = "kernels/mul_mm.metal"
ORIGINAL = "            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20);"

# A separate pipeline avoids imposing private rank storage on larger maps.
LAUNCH = r"""            auto pipeline = [&]() {
                const int64_t rows = int64_t(ne20)*ne21;
                if (next_down && tile_width == 64 && ne02 > 0 && ne02 <= 1024 &&
                    ne20 > 0 && ne02%ne20 == 0 && ne21 >= 256 &&
                    rows <= 65535 && rows <= int64_t(ne02)*64 &&
                    nb20 == sizeof(int32_t) && nb21 >= size_t(ne20)*sizeof(int32_t) &&
                    ((nb21 | bid_src2.offs | bid_tpe.offs | bid_ids.offs) & 3) == 0) {
                    const size_t bytes = GGML_PAD(2*size_t(ne02)*sizeof(uint32_t), 16);
                    const char * symbol = "kernel_mp_map_once";
                    auto p = ggml_metal_library_get_pipeline(lib, symbol);
                    if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, symbol, symbol, nullptr);
                    if (p.pipeline && ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(p) &&
                        bytes <= props_dev->max_theadgroup_memory_size) {
                        p.smem = bytes;
                        if (std::getenv("MP_TRACE_VERIFY"))
                            std::fprintf(stderr, "MP_MAP_ONCE %d %d %d\n", ne02, ne20, ne21);
                        return p;
                    }
                }
                return ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20);
            }();"""

SHADER = """
// Exactly one threadgroup, one thread per expert. Keep the existing map
// and entry buffers, including the flat token/slot ID for duplicate routes.
kernel void kernel_mp_map_once(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device const char * src2,
        device uint * descriptors,
        device int * entries,
        threadgroup char * shmem [[threadgroup(0)]],
        uint lane [[thread_index_in_threadgroup]],
        uint experts [[threads_per_threadgroup]]) {
    threadgroup atomic_uint * counts = (threadgroup atomic_uint *)shmem;
    threadgroup uint * bases = (threadgroup uint *)(counts + experts);
    atomic_store_explicit(counts + lane, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The launch requires an integral number of tokens per group of experts.
    // Consequently every iteration uses the same slot within its token.
    const uint slots = uint(args.ne20);
    const uint step = experts / slots;
    const uint first = lane / slots;
    const uint slot = lane % slots;
    uint tickets[64];
    #pragma unroll full
    for (uint i = 0; i < 64; ++i) {
        uint ticket = 0xffffffffu;
        const uint token = first + i*step;
        if (token < uint(args.ne21)) {
            const device int * ids = (const device int *)(src2 + ulong(token)*args.nb21);
            const uint expert = uint(ids[slot]);
            if (expert < experts) {
                const uint rank = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
                ticket = (expert << 16) | rank;
            }
        }
        tickets[i] = ticket;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // At most 65535 rows. Both exclusive prefixes fit in 16 bits.
    if (lane == 0) {
        uint start = 0, tile = 0;
        for (uint e = 0; e < experts; ++e) {
            const uint n = atomic_load_explicit(counts + e, memory_order_relaxed);
            bases[e] = (tile << 16) | start;
            start += n;
            tile += (n + 63u)/64u;
        }
        descriptors[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(counts + lane, memory_order_relaxed);
    const uint start = bases[lane] & 65535u;
    const uint tile = bases[lane] >> 16;
    for (uint i = 0; i*64u < count; ++i) {
        const uint base = 1u + 3u*(tile+i);
        descriptors[base] = lane;
        descriptors[base+1] = start+i*64u;
        descriptors[base+2] = min(64u, count-i*64u);
    }

    // Every valid (expert, rank) is unique, including duplicated top-k IDs.
    // No second read of src2 and no atomic scatter counter.
    #pragma unroll full
    for (uint i = 0; i < 64; ++i) {
        const uint ticket = tickets[i];
        if (ticket != 0xffffffffu) {
            const uint base = bases[ticket >> 16] & 65535u;
            entries[base + (ticket & 65535u)] = int(lane+i*experts);
        }
    }
}

"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    marker = "template<short ne20> // n_expert_used\nkernel void kernel_mul_mm_id_map0("
    src[MAP] = replace_once(src[MAP], marker, SHADER + marker)
    src[HOST] = replace_once(src[HOST], ORIGINAL, LAUNCH)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
