"""A count of the kernels that a graph sends, to see whether the end of a command buffer cuts a group of steps.

MP_TRACE_KERNELS=1   after every graph: its steps, its blocks and how often each kernel was sent. Off: one test of a number for each kernel.
MP_TRACE_WHOLE=1     the whole graph in one command buffer, so nothing is cut. Only for the count: the chip starts later.
group_check.py compares the two. It changes no result.
"""
from metalport.gguf.build_moe import replace_once
from .build_prefill import HOST

CONTEXT, DEVICE = HOST.replace("ops.cpp", "context.m"), HOST.replace("ops.cpp", "device.m")
COUNT = """static struct { const void * pipeline; char name[120]; long n; } mp_count_list[4096];
static int mp_count_n;
static bool mp_count_on(void) { static int on = -1; if (on < 0) on = getenv("MP_TRACE_KERNELS") != NULL; return on; }
static int mp_count_at(const void * pipeline, const char * name) {
    for (int i = 0; i < mp_count_n; ++i) if (mp_count_list[i].pipeline == pipeline) return i;
    if (mp_count_n == 4096) GGML_ABORT("too many kernels");
    mp_count_list[mp_count_n].pipeline = pipeline;
    snprintf(mp_count_list[mp_count_n].name, 120, "%s", name);
    return mp_count_n++;
}
void ggml_mp_count_report(int nodes, int blocks) {
    if (!mp_count_on()) return;
    fprintf(stderr, "MPKERNELS graph %d steps %d blocks\\n", nodes, blocks);
    for (int i = 0; i < mp_count_n; ++i) if (mp_count_list[i].n) { fprintf(stderr, "MPKERNEL %s %ld\\n", mp_count_list[i].name, mp_count_list[i].n); mp_count_list[i].n = 0; }
}
"""
COMPILE = "struct ggml_metal_pipeline_with_params ggml_metal_library_compile_pipeline(ggml_metal_library_t lib, const char * base, const char * name, ggml_metal_cv_t cv) {\n"
ADD = "        ggml_metal_pipelines_add(lib->pipelines, name, res.pipeline);\n"
SET = "    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];\n}\n\nvoid ggml_metal_encoder_set_bytes("
COMPUTE = "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {\n"
LOOP = "            for (int i0 = 0; i0 < gf->n_nodes; ) {\n                // a fusion cannot span"
CHUNK = "const int n_nodes_chunk = chunks && i0 > 64 ? gf->n_nodes : 256;"
FIRST = "if (i0 == 0 && before < 64 && gf->n_nodes - i1 >= 32) {"
DONE = "\n            return GGML_STATUS_SUCCESS;\n"


def apply(src):
    d, c = src[DEVICE], src[CONTEXT]
    d = replace_once(d, COMPILE, COUNT + COMPILE)
    d = replace_once(d, ADD, "        if (mp_count_on()) mp_count_at(res.pipeline, name);\n" + ADD)
    d = replace_once(d, SET, '    if (mp_count_on()) ++mp_count_list[mp_count_at(pipeline.pipeline, "unknown")].n;\n' + SET)
    c = replace_once(c, COMPUTE, "void ggml_mp_count_report(int nodes, int blocks);\n" + COMPUTE)
    c = replace_once(c, LOOP, '            static int mp_whole = -1;\n            if (mp_whole < 0) mp_whole = getenv("MP_TRACE_WHOLE") != NULL;\n            int mp_blocks = 0;\n' + LOOP)
    c = replace_once(c, CHUNK, CHUNK.replace("chunks && i0 > 64", "mp_whole || (chunks && i0 > 64)") + "\n                ++mp_blocks;")
    c = replace_once(c, FIRST, FIRST.replace("(i0", "(!mp_whole && i0"))
    c = replace_once(c, DONE, DONE.replace("return", "ggml_mp_count_report(gf->n_nodes, mp_blocks);\n            return"))
    return {**src, DEVICE: d, CONTEXT: c}
