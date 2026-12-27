"""Timestamp CPU encoding and GPU execution of every command buffer.

Diagnostic only. Kernels, chunk boundaries and submission order are unchanged.
All times use the mach clock, the same base as GPUStartTime.
"""
from . import build_replay_fold
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("queueTrace",)
CONTEXT = "ggml-metal-context.m"


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_replay_fold.patch_sources(raw, "replayFold")
    text = src[CONTEXT]
    text = replace_once(text, "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {",
        """#include <time.h>
static double mp_queue_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6; }
enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    static int mp_queue_serial = 0;
    const int mp_graph = mp_queue_serial++;
    const double mp_enter = mp_queue_now();""")
    text = replace_once(text, "            for (int i0 = 0; i0 < gf->n_nodes; ) {\n",
        "            for (int i0 = 0; i0 < gf->n_nodes; ) {\n                const double mp_begin = mp_queue_now();\n")
    text = replace_once(text, """                [cmd_buf commit];

                // checked and released by""", """                const double mp_end = mp_queue_now();
                const int mp_total = gf->n_nodes, mp_from = i0, mp_to = i1;
                const long long mp_rows = gf->nodes[gf->n_nodes-1]->ne[1];
                [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    fprintf(stderr, "MPTRACE QUEUE %d %d %lld %d %d %.4f %.4f %.4f %.4f %.4f\\n",
                        mp_graph, mp_total, mp_rows, mp_from, mp_to, mp_enter, mp_begin, mp_end,
                        done.GPUStartTime*1e3, done.GPUEndTime*1e3);
                }];
                [cmd_buf commit];

                // checked and released by""")
    src[CONTEXT] = text
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
