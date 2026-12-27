"""Optional, NOT bit-exact: prompt attention reads its cache rows as INT8.

Window attention waits for memory: at 16K keys four neighbouring tokens still gather about 9 GB of FP16 keys and
values per layer and 4,096 tokens. Before each attention step this build rounds the cache once to INT8, one scale
per key row and per value row, into scratch behind the output. That reads at most 2 KB per cache row, once. The
windows then gather half the bytes and widen them to half in threadgroup memory. The cache itself stays FP16, so
draft checks, saved states and every other kernel are unchanged.
kv8: on t_expert_any:expertAny. kv8Two: windows of two tokens instead of four. Audit modes print each use.
"""
from . import build_t_expert_any as any_count
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

PARTS = {"kv8": 4, "kv8Two": 2}
MODES = tuple(m + a for m in PARTS for a in ("", "Audit"))
HASHES = any_count.HASHES

ROUND = r"""// Round every cache row to INT8 with its own scale. Order: keys then values, each [kv head][row][D].
kernel void kernel_mp_window_round(constant mp_window_args & a [[buffer(0)]], device const half * k [[buffer(1)]],
        device const half * v [[buffer(2)]], device char4 * out [[buffer(3)]], device float * scales [[buffer(4)]],
        uint3 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const half4 * from = (device const half4 *)((at.z ? v : k) + at.y*a.kvhead + ulong(at.x)*a.row);
    const ulong row = ulong(at.z*a.kvheads + at.y)*a.keys + at.x;
    const float4 x = float4(from[lane]), y = float4(from[lane + 32]), top = max(abs(x), abs(y));
    const float limit = simd_max(max(max(top.x, top.y), max(top.z, top.w)));
    const float scale = limit > 0 ? limit/127 : 1, inv = 1/scale;
    out += row*(MP_WINDOW_D/4);
    out[lane] = char4(clamp(rint(x*inv), -127.f, 127.f));
    out[lane + 32] = char4(clamp(rint(y*inv), -127.f, 127.f));
    if (lane == 0) scales[row] = scale;
}

"""


def apply(src, window=4, audit=False):
    m, h = src[MATMUL], src[HOST]
    # Kernel: gather INT8 rows, widen them on the way into threadgroup memory.
    mark = "template<int W>\nkernel void kernel_mp_window_attention("
    m = replace_once(m, mark, ROUND + mark)
    m = replace_once(m, "        device const half * k [[buffer(2)]], device const half * v [[buffer(3)]], device const half * mask [[buffer(4)]],\n        device const int * list [[buffer(5)]], device float * dst [[buffer(6)]], threadgroup float * scores",
                     "        device const char4 * k [[buffer(2)]], device const float * scales [[buffer(3)]], device const half * mask [[buffer(4)]],\n        device const int * list [[buffer(5)]], device float * dst [[buffer(6)]], threadgroup float * scores")
    m = replace_once(m, "    k += tg.y*a.kvhead;\n    v += tg.y*a.kvhead;\n    list += tg.x*a.stride;\n    auto tq",
                     "    k += ulong(tg.y)*a.keys*(D/4);\n    scales += ulong(tg.y)*a.keys;\n    const ulong values = ulong(a.kvheads)*a.keys;\n    list += tg.x*a.stride;\n    auto tq")
    m = replace_once(m, "    const auto gather = [&](device const half * from, int at) {", "    const auto gather = [&](ulong from, int at) {")
    m = replace_once(m, "row < 0 ? half4(0) : ((device const half4 *)(from + ulong(row)*a.row))[i%(D/4)];\n        }\n    };\n    for (int at = 0; at < a.stride && list[at] >= 0; at += C) {\n        gather(k, at);",
                     "row < 0 ? half4(0) : half4(float4(k[(from + row)*(D/4) + i%(D/4)])*scales[from + row]);\n        }\n    };\n    for (int at = 0; at < a.stride && list[at] >= 0; at += C) {\n        gather(0, at);")
    m = replace_once(m, "        gather(v, at);\n", "        gather(values, at);\n")
    # Host: room for the rounded cache behind the rounded queries, one more dispatch before the wait.
    old = "size_t(op->src[0]->ne[1]*op->src[0]->ne[2])*256*sizeof(ggml_fp16_t) + mp_window_spare(op) : 0;"
    h = replace_once(h, old, old.replace(" : 0;", " + mp_window_cache(op) : 0;"))
    mark = "static size_t mp_window_queries(const ggml_tensor * op) {"
    h = replace_once(h, mark, """static size_t mp_window_cache(const ggml_tensor * op) { // rounded keys and values, then their scales
    return size_t(op->src[1]->ne[1]*op->src[1]->ne[2])*2*(256 + sizeof(float));
}
""" + mark)
    if window != 4:
        h = replace_once(h, "    int window = 4; //", f"    int window = {window}; //")
    h = replace_once(h, 'pick = get("kernel_mp_window_rows");', 'pick = get("kernel_mp_window_rows"), small8 = get("kernel_mp_window_round");')
    h = replace_once(h, "    if (!load.pipeline || !pick.pipeline || !main.pipeline ||", "    if (!load.pipeline || !pick.pipeline || !small8.pipeline || !main.pipeline ||")
    old = "    auto enc = ctx->enc;\n    ggml_metal_encoder_set_pipeline(enc, load);\n"
    h = replace_once(h, old, """    const size_t rows8 = size_t(args.keys)*args.kvheads*2;
    const auto cache = shifted(halves, size_t(args.queries)*args.heads*256*sizeof(ggml_fp16_t)), scales = shifted(cache, rows8*256);
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, small8);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 2);
    ggml_metal_encoder_set_buffer(enc, cache, 3);
    ggml_metal_encoder_set_buffer(enc, scales, 4);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.keys, args.kvheads, 2, 32, 1, 1);
""" + ('    std::fprintf(stderr, "MPTRACE KV8 %d %d\\n", args.keys, args.queries);\n' if audit else "") + "    ggml_metal_encoder_set_pipeline(enc, load);\n")
    old = """    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m), 4);
    ggml_metal_encoder_set_buffer(enc, lists, 5);
"""
    h = replace_once(h, old, old.replace("ggml_metal_get_buffer_id(k)", "cache").replace("ggml_metal_get_buffer_id(op->src[2])", "scales"))
    return {**src, MATMUL: m, HOST: h}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    return apply(any_count.patch_sources(raw, "expertAny" + ("Audit" if audit else "")), PARTS[mode.removesuffix("Audit")], audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
