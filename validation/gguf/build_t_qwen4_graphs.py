"""A graph for each small number of rows, kept in both modes. Every score bit stays the same.

A check of drafted rows has 2 to 16 rows and often another number than the last one. llama.cpp b13044 keeps only the last graph and builds it
anew for another number of rows. For Qwen4 (7,283 nodes) that takes 4 ms of the processor's time on an M4 Max, while the graphics chip waits.
Here a context keeps a graph with its own small scheduler for each number of rows up to 16, at most KEEP of them: the one that waited longest goes
first. llama.cpp's own check decides at every use whether a kept graph still fits, and what makes llama.cpp forget its last graph makes it forget
these. MP_M2_NO=GRAPHS turns it off.
The engine keeps them for Qwen4 with DFlash2 only. That gives 12% more tokens a second on an M4 Max (8 to 18% in five texts, 4 visits in turns) and 4% on an M5
(31 December 2026), for about 0.5 GB in a worker in use, nearly all of it ordinary memory of the processor. With MTP it gave 0 to 0.3%. A kept graph that needs a larger buffer gives its old one back only when the chip is done with it, see build_t_chain_free: before that, requests
with drafted steps across a multiple of 256 tokens failed with Metal's Invalid Resource.
"""
from metalport.gguf.build_moe import replace_once

CONTEXT = "src/llama-context.cpp"
HEADER = "src/llama-context.h"
KEEP = 8

CODE = r"""
static bool mp_graphs_on() {
    static const bool on = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "GRAPHS"); }();
    return on;
}

// The graph and scheduler for this number of rows come to the front, the others wait. 0 is llama.cpp's own pair.
void llama_context::mp_graphs_select(uint32_t rows) {
    const bool own = mp_graphs_on() && rows >= 1 && rows <= 16 && !cparams.pipeline_parallel && !cparams.cb_eval && !opt_ctx;
    const uint32_t key = own ? 2*rows + (n_outputs > 0) : 0;
    if (key == mp_graph_key) return;
    synchronize();
    if (mp_graph_key) {                                     // put the present one back
        auto & old = mp_graphs[mp_graph_key];
        std::swap(sched, old.sched);
        std::swap(gf_res_prev[mp_graph_key & 1], old.res);
        std::swap(gf_res_prev_active, old.active);
        mp_graph_key = 0;
    }
    if (!key) return;
    if (!mp_graphs.count(key) && mp_graphs.size() >= KEEP_GRAPHS) {
        auto oldest = mp_graphs.begin();
        for (auto it = mp_graphs.begin(); it != mp_graphs.end(); ++it) if (it->second.used < oldest->second.used) oldest = it;
        mp_graphs.erase(oldest);
    }
    auto & next = mp_graphs[key];
    if (!next.sched) {
        next.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
        ggml_backend_sched_set_copy_callback(next.sched.get(), sched_copy_experts, this);
        ggml_backend_sched_set_realloc_callback(next.sched.get(), sched_graph_realloc, this);
        next.res = std::make_unique<llm_graph_result>(sched_params_cur.max_nodes);
    }
    std::swap(sched, next.sched);
    std::swap(gf_res_prev[key & 1], next.res);
    std::swap(gf_res_prev_active, next.active);
    next.used = ++mp_graph_uses;
    mp_graph_key = key;
}

// Whatever makes llama.cpp forget its last graph makes it forget these as well.
void llama_context::mp_graphs_drop() {
    if (mp_graphs.empty()) return;
    mp_graphs_select(0);
    synchronize();
    mp_graphs.clear();
}

""".replace("KEEP_GRAPHS", str(KEEP))


def context(text):
    text = replace_once(text, "\nvoid llama_context::sched_new(const sched_params & params) {\n", CODE + "void llama_context::sched_new(const sched_params & params) {\n")
    text = replace_once(text, """    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
""", """    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
    mp_graphs_drop();
""")
    text = replace_once(text, "    sched_need_reserve = false;\n\n    LLAMA_LOG_INFO(", "    sched_need_reserve = false;\n    mp_graphs_drop();\n\n    LLAMA_LOG_INFO(")
    text = replace_once(text, "        // reset the previous graph results to make sure that they won't be reused\n", "        mp_graphs_drop();\n        // reset the previous graph results to make sure that they won't be reused\n")
    text = replace_once(text, "    ggml_backend_sched_reset(sched.get());\n\n    // when the scheduler is reset, we cannot reuse old graphs",
                        "    mp_graphs_drop();\n    ggml_backend_sched_reset(sched.get());\n\n    // when the scheduler is reset, we cannot reuse old graphs")
    text = replace_once(text, "    auto * res = get_gf_res_prev();\n    auto * gf  = res->get_gf();\n", "    mp_graphs_select(ubatch.n_tokens);\n    auto * res = get_gf_res_prev();\n    auto * gf  = res->get_gf();\n")
    head = "" if "#include <cstdlib>" in text else "#include <cstdlib>\n"
    return head + ("" if "#include <cstring>" in text else "#include <cstring>\n") + text


def header(text):
    text = replace_once(text, "    llm_graph_result * get_gf_res_prev();\n", "    llm_graph_result * get_gf_res_prev();\n    void mp_graphs_select(uint32_t rows);\n    void mp_graphs_drop();\n")
    return replace_once(text, "    llm_graph_result * gf_res_prev_active = nullptr;\n", """    llm_graph_result * gf_res_prev_active = nullptr;

    // build_t_qwen4_graphs: a graph and a scheduler for each small number of rows. The key is 2*rows + (has outputs)
    struct mp_graph { ggml_backend_sched_ptr sched; llm_graph_result_ptr res; llm_graph_result * active = nullptr; uint64_t used = 0; };
    std::map<uint32_t, mp_graph> mp_graphs;
    uint32_t mp_graph_key = 0;
    uint64_t mp_graph_uses = 0;
""")


def sources():
    return {CONTEXT: context, HEADER: header}
