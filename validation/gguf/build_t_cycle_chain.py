"""Exact kernels unchanged: lets the worker submit a whole chain of draft graphs without waiting.

chain: shortAll plus t_cycle_chain.h. Without a worker that asks for it, nothing changes.
The matching worker is build_t_cycle_worker.py.
"""
from pathlib import Path

from . import build_t_prompt_short as short
from .build_moe import build_variants, replace_once

CONTEXT, BACKEND, MISC = "ggml-metal-context.m", "ggml-metal.cpp", "kernels/misc.metal"
HASHES = short.HASHES
MODES = ("chain",)
CODE = Path(__file__).with_name("t_cycle_chain.h")

KERNEL = r"""

struct mp_chain_best { float value; uint at; };

// First maximum of 512 scores, one SIMD group.
kernel void kernel_mp_chain_part(
        device const float * x [[buffer(0)]], device mp_chain_best * out [[buffer(1)]], constant int & n [[buffer(2)]],
        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    float top = -MAXFLOAT;
    uint at = 0xffffffffu;
    const uint from = g*512 + t*16, to = min(from + 16, uint(n));
    for (uint i = from; i < to; ++i) if (x[i] > top) { top = x[i]; at = i; }
    const float best = simd_max(top);
    const uint first = simd_min(top == best ? at : 0xffffffffu);
    if (t == 0) { out[g].value = best; out[g].at = first; }
}

kernel void kernel_mp_chain_best(
        device const mp_chain_best * x [[buffer(0)]], device int * out [[buffer(1)]], constant int & n [[buffer(2)]],
        uint t [[thread_index_in_threadgroup]]) {
    float top = -MAXFLOAT;
    uint at = 0xffffffffu;
    for (uint i = t; i < uint(n); i += 32) if (x[i].value > top) { top = x[i].value; at = x[i].at; }
    const float best = simd_max(top);
    const uint first = simd_min(top == best ? at : 0xffffffffu);
    if (t == 0) out[0] = first == 0xffffffffu ? 0 : int(first);
}

kernel void kernel_mp_chain_copy(
        device const float4 * x [[buffer(0)]], device float4 * out [[buffer(1)]], uint i [[thread_position_in_grid]]) { out[i] = x[i]; }
"""


def apply(src):
    text = src[CONTEXT]
    mark = "void ggml_metal_synchronize(ggml_metal_t ctx) {\n"
    text = replace_once(text, mark, "#include <time.h>\nstatic bool mp_chain_waits(void);\n" + mark + "    if (!mp_chain_waits()) return;\n")
    # The chain code needs the buffer lookup, and the graph code needs the chain.
    mark = "void ggml_metal_set_tensor_async(ggml_metal_t ctx,"
    text = replace_once(text, mark, CODE.read_text() + "\nstatic bool mp_chain_waits(void) { return !mp_chain.hold; }\n\n" + mark)
    mark = "void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {\n"
    text = replace_once(text, mark, mark + "    if (offset == 0 && size == ggml_nbytes(tensor) && mp_chain_read(tensor)) return;\n")
    # Trace only: the copy buffers that follow a graph.
    start = text.index(mark)
    stop = text.index("        [cmd_buf commit];\n", start)
    text = text[:stop] + "        mp_chain_note(cmd_buf, -2, 0);\n" + text[stop:]
    head = text.index("if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {")
    body = text[head:]
    body = body.replace("                [cmd_buf enqueue];\n", "                [cmd_buf enqueue];\n                if (i0 == 0) mp_chain_before(cmd_buf);\n", 1)
    body = body.replace("                [cmd_buf commit];\n", "                if (i1 == gf->n_nodes) mp_chain_after(cmd_buf);\n                mp_chain_note(cmd_buf, gf->n_nodes, i0);\n                [cmd_buf commit];\n", 1)
    if body.count("mp_chain_") != 3:
        raise ValueError("Unexpected submission loop")
    src[CONTEXT] = text[:head] + body

    text = src[BACKEND]
    mark = "// shared buffer\n" if text.count("// shared buffer\n") == 1 else "static void ggml_backend_metal_buffer_shared_free_buffer(ggml_backend_buffer_t buffer) {\n"
    text = replace_once(text, mark, 'extern "C" {\nbool mp_chain_write(struct ggml_tensor * t, const void * data, size_t offset, size_t size);\nvoid mp_chain_drain(void);\nconst void * mp_chain_api(void);\n}\n\n' + mark)
    mark = "static void ggml_backend_metal_buffer_shared_free_buffer(ggml_backend_buffer_t buffer) {\n"
    text = replace_once(text, mark, mark + "    mp_chain_drain();\n")
    mark = "    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);\n"
    first = text.index(mark)
    text = text[:first] + "    if (mp_chain_write(tensor, data, offset, size)) return;\n" + text[first:]
    mark = '    if (strcmp(name, "ggml_backend_get_features") == 0) {\n'
    text = replace_once(text, mark, '    if (strcmp(name, "mp_chain_api") == 0) {\n        return (void *) mp_chain_api;\n    }\n' + mark)
    src[BACKEND] = text
    src[MISC] += KERNEL
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(short.patch_sources(raw, "shortAll"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
