"""Optional, NOT bit-exact: the best prompt stack for prompts of any length.

Two of its kernels only took round token counts: window attention a multiple of 8, the block kernel of the
gated delta net a multiple of 16. Every other chunk ran the slower ordinary kernels. That is nearly always
the last chunk of a prompt, up to 4,096 tokens.
expertAny: t_expert_best:expertBestHalf with both limits removed.
- Attention: windows of four queries as before, and the 1 to 3 left over run as one smaller window.
  (Letting the last window overlap the one before made the kernel half as slow again, run 101916.)
- Delta net: the ordinary kernel, which runs first anyway, also takes the first count % 16 tokens.
Round counts run exactly as before. apply() works on any sources that hold both kernels.
"""
from . import build_t_expert_best as best
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MODES = ("expertAny", "expertAnyAudit")
HASHES = best.HASHES


def attention(src):
    kernels, host = src[MATMUL], src[HOST]
    last = 'template [[host_name("kernel_mp_window_attention_8")]] kernel mp_window_attention_t kernel_mp_window_attention<8>;\n'
    kernels = replace_once(kernels, last, last + "".join(
        f'template [[host_name("kernel_mp_window_attention_{w}")]] kernel mp_window_attention_t kernel_mp_window_attention<{w}>;\n' for w in (1, 3)))
    host = replace_once(host, "q->ne[1] >= 256 && q->ne[1] % 8 == 0 && q->ne[3] == 1", "q->ne[1] >= 256 && q->ne[3] == 1")
    # The list of the last window may be longer than its few rows of the scratch, so leave room for a full one.
    host = replace_once(host, "    return mp_window_fits(op) ? size_t(op->src[0]->ne[1]*op->src[0]->ne[2])*256*sizeof(ggml_fp16_t) : 0;",
                        "    return mp_window_fits(op) ? size_t(op->src[0]->ne[1]*op->src[0]->ne[2])*256*sizeof(ggml_fp16_t) + mp_window_spare(op) : 0;")
    mark = "static size_t mp_window_queries(const ggml_tensor * op) {"
    host = replace_once(host, mark, "static size_t mp_window_spare(const ggml_tensor * op) { return op->src[0]->ne[1] % 4 ? GGML_PAD(op->src[1]->ne[1], 32)*sizeof(int32_t) : 0; }\n" + mark)
    host = replace_once(host, "    halves.offs += list_bytes;\n", """    halves.offs += list_bytes + mp_window_spare(op);
    // Queries left over by the windows run as one smaller window, on buffers that start at the first of them.
    const int whole = args.queries/window*window, rest = args.queries - whole;
    auto small = args;
    small.window = rest;
    auto tail = rest ? get("kernel_mp_window_attention_" + std::to_string(rest)) : main;
    if (!tail.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(tail) < 256) return false;
    auto shifted = [&](ggml_metal_buffer_id b, size_t bytes) { b.offs += bytes; return b; };
    const size_t list_at = size_t(whole/window)*args.stride*sizeof(int32_t), mask_at = whole*m->nb[1];
""")
    old = "    ggml_metal_encoder_dispatch_threadgroups(enc, args.queries/window, 1, 1, 32, 1, 1);\n"
    host = replace_once(host, old, old + """    if (rest) {
        ggml_metal_encoder_set_bytes(enc, &small, sizeof(small), 0);
        ggml_metal_encoder_set_buffer(enc, shifted(ggml_metal_get_buffer_id(m), mask_at), 1);
        ggml_metal_encoder_set_buffer(enc, shifted(lists, list_at), 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 32, 1, 1);
    }
""")
    old = "    ggml_metal_encoder_dispatch_threadgroups(enc, args.queries/window, args.kvheads, 1, 256, 1, 1);\n"
    host = replace_once(host, old, old + """    if (rest) {
        ggml_metal_encoder_set_pipeline(enc, tail);
        ggml_metal_encoder_set_bytes(enc, &small, sizeof(small), 0);
        ggml_metal_encoder_set_buffer(enc, shifted(halves, size_t(whole)*8*256*sizeof(ggml_fp16_t)), 1);
        ggml_metal_encoder_set_buffer(enc, shifted(ggml_metal_get_buffer_id(m), mask_at), 4);
        ggml_metal_encoder_set_buffer(enc, shifted(lists, list_at), 5);
        ggml_metal_encoder_set_buffer(enc, shifted(ggml_metal_get_buffer_id(op), size_t(whole)*args.heads*256*sizeof(float)), 6);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, args.kvheads, 1, 256, 1, 1);
    }
""")
    return {**src, MATMUL: kernels, HOST: host}


def delta(src):
    host = src[HOST]
    host = replace_once(host, "v->ne[2] < 256 || v->ne[2] % 16 || v->ne[2] > 65536", "v->ne[2] < 256 || v->ne[2] > 65536")
    host = replace_once(host, "            before.ne22 = 0;\n", "            const int lead = ne22 % 16;   // these tokens go through the ordinary kernel\n            before.ne22 = lead;\n")
    host = replace_once(host, "            int dims[6] = {ne22, ne21, ne11,", "            int dims[6] = {ne22 - lead, ne21, ne11,")
    old = """            ggml_metal_encoder_set_buffer(enc, scratch, 7);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 8);
            ggml_metal_encoder_set_pipeline(enc, plan);
"""
    host = replace_once(host, old, """            ggml_metal_encoder_set_buffer(enc, scratch, 7);
            for (int i = 0; i < 5; ++i) {
                auto from = ggml_metal_get_buffer_id(op->src[i]);
                from.offs += size_t(lead)*(i < 3 ? op->src[i]->nb[2] : ne21*sizeof(float));
                ggml_metal_encoder_set_buffer(enc, from, i + 1);
            }
            auto to = ggml_metal_get_buffer_id(op);
            to.offs += size_t(lead)*ne21*ne20*sizeof(float);
            ggml_metal_encoder_set_buffer(enc, to, 8);
            ggml_metal_encoder_set_pipeline(enc, plan);
""")
    return {**src, HOST: host}


def apply(src):
    return delta(attention(src))


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(best.patch_sources(raw, mode.replace("expertAny", "expertBestHalf")))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
# parts 357fc7e68697 dcd35ccd2656
