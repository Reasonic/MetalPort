"""The chip starts a check of Qwen4 sooner. Exact mode: every score bit stays the same, measured at 1, 2, 3, 4 and 8 rows.
Fast mode is meant to keep them too. In a first version it did not from 2 rows on (KL up to 4e-4): the new border moved all later ones.

Every token of Qwen4 needs a row of the word table and 16 rows of a table for word groups (11 GB, read from the disk when needed). llama.cpp looks them
up on the processor, in a part of the graph of its own, and the graphics chip starts only when that is done. Up to 16 tokens at a time it goes another way
here: the words' rows are a plain input, and the chip starts with the first layer while the processor still fetches the other rows, which are only used
in the second one. The command buffer that reads them is sent after they are there, so nothing has to wait for a signal.
Both take the same conversion function as llama.cpp's lookup. MP_M2_NO=EARLY turns it off.
"""
from metalport.gguf.build_moe import replace_once

CONTEXT, GRAPH = "ggml-metal-context.m", "src/models/qwen4exp.cpp"
MOST = 16       # tokens. More of them are a prompt, where several threads look the rows up

LATE = r"""
// build_t_qwen4_start: an input that libllama writes only when the first step that reads it is about to be sent.
static struct { const char * name; void (*fill)(float *, void *); void * user; } mp_late;
__attribute__((visibility("default"))) void mp_late_input(const char * name, void (*fill)(float *, void *), void * user) {
    if (!fill && mp_late.user != user) return;      // an input that goes away takes back only its own
    mp_late.name = name; mp_late.fill = fill; mp_late.user = user;
}
// The first node that reads it, or -1.
static int mp_late_find(struct ggml_cgraph * gf, struct ggml_tensor ** input) {
    if (!mp_late.fill) return -1;
    for (int i = 0; i < gf->n_nodes; ++i) for (int j = 0; j < GGML_MAX_SRC; ++j) {
        struct ggml_tensor * t = gf->nodes[i]->src[j];
        if (t && t->view_src) t = t->view_src;
        if (t && t->op == GGML_OP_NONE && strstr(t->name, mp_late.name)) { *input = t; return i; }
    }
    return -1;
}
static void mp_late_write(struct ggml_tensor * input) {
    float * rows = malloc(ggml_nbytes(input));
    GGML_ASSERT(rows);
    mp_late.fill(rows, mp_late.user);
    ggml_backend_tensor_set(input, rows, 0, ggml_nbytes(input));
    free(rows);
    mp_late.fill = NULL; mp_late.user = NULL;
}

"""
LATE_AT = "static void mp_chain_note("


def metal(src):
    s = replace_once(src[CONTEXT], LATE_AT, LATE.lstrip("\n") + LATE_AT)
    s = replace_once(s, "        ctx->gf = gf;\n\n", "        ctx->gf = gf;\n        struct ggml_tensor * late = NULL;\n        const int late_at = mp_late_find(gf, &late);\n        // MP_LATE=now writes it before anything is sent, with the same borders: if that changes a score, a step has read too early\n        static int now = -1;\n        if (now < 0) { const char * when = getenv(\"MP_LATE\"); now = when && !strcmp(when, \"now\"); }\n        int kept = -1;      // where the piece began that the late input has cut in two\n        if (late && now) mp_late_write(late);\n\n")
    s = replace_once(s, """                    i1 += ggml_metal_fusion_max(gf, i1);
                    if (i0 == 0 && before < 64""", """                    i1 += ggml_metal_fusion_max(gf, i1);
                    if (late && before > i0 && before <= late_at && i1 > late_at) { i1 = before; kept = i0; break; }     // send what does not need the late input
                    if (i0 == 0 && before < 64""")
    s = replace_once(s, "                i1 = MIN(i1, gf->n_nodes);\n", "                i1 = MIN(i1, gf->n_nodes);\n                if (late && i1 > late_at) { if (!now) mp_late_write(late); late = NULL; }\n")
    # Kernels join steps only within a piece. So all other borders stay where they were, and the same steps are joined.
    s = replace_once(s, "                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {\n", "                const int end = MIN((kept < 0 ? i0 : kept) + n_nodes_chunk, gf->n_nodes);\n                kept = -1;\n                while (i1 < end) {\n")
    return {**src, CONTEXT: replace_once(s, "        // the main thread commits the first few commands immediately\n", "        if (late && !now) mp_late_write(late);\n\n        // the main thread commits the first few commands immediately\n")}


CODE = r"""
// ---- build_t_qwen4_start: lookups for a few tokens without a part of the graph on the processor ----
typedef void (*mp_late_t)(const char *, void (*)(float *, void *), void *);
static mp_late_t mp_late() {
    static const mp_late_t call = [] {
        const char * no = std::getenv("MP_M2_NO");
        return no && std::strstr(no, "EARLY") ? nullptr : (mp_late_t) dlsym(RTLD_DEFAULT, "mp_late_input");
    }();
    return call;
}
static bool mp_table(const ggml_tensor * t) {       // can be read here, row by row, with the function that GET_ROWS uses
    return t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer) && ggml_is_quantized(t->type) && ggml_is_matrix(t) && ggml_get_type_traits(t->type)->to_float;
}
static void mp_lookup(const ggml_tensor * t, const int32_t * rows, size_t n, float * out) {
    const auto convert = ggml_get_type_traits(t->type)->to_float;
    for (size_t i = 0; i < n; ++i) {
        GGML_ASSERT(rows[i] >= 0 && rows[i] < t->ne[1]);
        convert((const char *) t->data + size_t(rows[i])*t->nb[1], out + i*t->ne[0], t->ne[0]);
    }
}
// MP_CHECK_TRACE=1: how many of the rows still have to come from the disk, and when they are there.
static void mp_trace_rows(const char * what, const ggml_tensor * t, const std::vector<int32_t> & rows) {
    static const bool on = std::getenv("MP_CHECK_TRACE") != nullptr;
    if (!on) return;
    int missing = 0;
    const size_t page = sysconf(_SC_PAGESIZE);
    for (int32_t r : rows) {
        char there = 0;
        const auto at = uintptr_t(t->data) + size_t(r)*t->nb[1];
        missing += !mincore((void *) (at/page*page), 1, &there) && !(there & MINCORE_INCORE);
    }
    fprintf(stderr, "MPLATE %s %.3f missing %d of %zu\n", what, clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6, missing, rows.size());
}
static bool mp_early(const llama_ubatch & ubatch, const ggml_tensor * table) {
    return mp_late() && ubatch.token && !ubatch.is_mixed() && ubatch.n_tokens <= MOST_TOKENS && mp_table(table);
}

class mp_input_words : public llm_graph_input_i {
public:
    mp_input_words(const ggml_tensor * table, ggml_tensor * words) : table(table), words(words) {}
    void set_input(const llama_ubatch * ubatch) override {
        std::vector<float> rows(ggml_nelements(words));
        mp_lookup(table, ubatch->token, ubatch->n_tokens, rows.data());
        ggml_backend_tensor_set(words, rows.data(), 0, ggml_nbytes(words));
    }
    bool can_reuse(const llm_graph_params & params) override { return mp_early(params.ubatch, table) && words->ne[1] == params.ubatch.n_tokens; }
    const ggml_tensor * table;
    ggml_tensor * words;        // F32 [n_embd, n_tokens]
};

""".replace("MOST_TOKENS", str(MOST))


def graph(text):
    at = text.index("\nllama_model_qwen4exp::graph::graph(const llm_graph_params & params) :")
    text = "#include <dlfcn.h>\n#include <sys/mman.h>\n#include <time.h>\n#include <unistd.h>\n" + text[:at] + CODE + text[at:]
    text = replace_once(text, "    ggml_tensor * inpL = build_inp_embd(model.tok_embd);\n", """    ggml_tensor * inpL;
    if (ple_emb && mp_early(ubatch, model.tok_embd) && hparams.n_embd_inp() == n_embd && hparams.f_embedding_scale == 0.0f && !hdmd && loras->empty()) {
        inpL = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inpL);
        res->add_input(std::make_unique<mp_input_words>(model.tok_embd, inpL));
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }
""")
    text = replace_once(text, "    virtual ~llm_graph_input_qwen4exp_ple() = default;\n", """    virtual ~llm_graph_input_qwen4exp_ple() { if (late) mp_late()(nullptr, nullptr, this); }

    // build_t_qwen4_start: the looked-up rows themselves, F32 [ple_head_dim*ple_n_heads, n_tokens], written when the first step that reads them is sent
    ggml_tensor * late = nullptr;
    std::vector<int32_t> wanted;
    static void fill(float * out, void * user) {
        const auto * me = (const llm_graph_input_qwen4exp_ple *) user;
        mp_trace_rows("write", me->model.per_layer_tok_embd, me->wanted);
        mp_lookup(me->model.per_layer_tok_embd, me->wanted.data(), me->wanted.size(), out);
        mp_trace_rows("done", me->model.per_layer_tok_embd, me->wanted);
    }
""")
    text = replace_once(text, "        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;\n", """        if (late) return late->ne[1] == params.ubatch.n_tokens && mp_early(params.ubatch, model.per_layer_tok_embd);
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
""")
    text = replace_once(text, "    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));\n", """    if (late) {
        wanted = std::move(idx);
        mp_late()("mp_late_rows", fill, this);
        return;
    }
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
""")
    text = replace_once(text, "        if (prefetch) {\n            llama_prefetch_rows(ple", "        mp_trace_rows(\"ask\", ple, idx);\n        if (prefetch) {\n            llama_prefetch_rows(ple")
    return replace_once(text, "    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);\n", """    if (mp_early(ubatch, model.per_layer_tok_embd) && !model.per_layer_tok_embd_s) {
        ggml_tensor * late = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim*n_heads, n_tokens);
        ggml_set_input(late);
        ggml_set_name(late, "mp_late_rows");
        ple_inp->late = late;
        res->add_input(std::move(ple_inp));
        return late;
    }

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
""")


def sources(before):
    """The changed file of llama.cpp itself, on top of the changes that others make."""
    first = before.get(GRAPH, lambda text: text)
    return {**before, GRAPH: lambda text: graph(first(text))}
