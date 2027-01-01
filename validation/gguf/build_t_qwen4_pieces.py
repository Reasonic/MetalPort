"""Qwen4 prompts in pieces: the GPU and the Neural Engine work on different pieces at once. Fast mode, Macs without a GPU matrix unit. NOT bit-exact.

A third of Qwen4's reading time are large dense products with the same weights for every token: the input product of the linear attention
(attn_qkv_gate, 2,048 x 12,288), the query of the full attention (2,048 x 8,192) and the output of both (4,096 x 2,048). The GPU is close to its limit
with them (5.5 of 5.8 T products/s on an M4 Max). The Neural Engine does them in INT8 at 8 to 12 T products/s while the GPU goes on with
another piece of the prompt. It has two parts:
  graph(), header()  libllama: layers 2 to n - 1 in two pieces. Same operations and the same caches, another order. A piece continues with the
                     delta net's state and the last three rows of the piece before it. The layer with the per-layer embeddings (the second) starts
                     them, the last one, which needs only the output rows, takes all tokens together.
  metal()            the hand-over of a product and, before a later node touches the result, the adding of its parts. As build_t_muse_halves:
                     INT8 weights with one scale for a row. Each input goes in twice, as the high and the low part of a 15-bit number with one
                     scale for a token: the Neural Engine has the time, and the GPU needs no work for columns with large inputs.
A layer of a piece has three steps: open (mixing the streams, first products), middle (delta net or attention, its output product) and close (experts).
In the order close(t - 2), middle(t - 1), open(t) every product has other GPU work to finish in: the input product the experts of the other piece,
the output product the opening of the next one. More and smaller pieces overlap as well, but the experts work in tiles of 32 tokens, and fewer are full.
It needs macOS 26, MP_M2_UNIT=1 (or an M4 Max) and MP_SHARE=FOLDER with the models that models() writes: they hold no weights. Without one of them the
prompt stays on the GPU. The engine sets MP_READ_NE=1 on an M4 Max if the models are there, MP_READ_NE=0 turns it off: its rounding changes more of the most likely tokens than Muse's does. MP_SHARE_CPU=1 calculates the same sums on the CPU, MP_READ_PIECE sets the tokens of a piece.
It calls the hand-over of build_t_muse_halves (mp_pair_*, mp_share_surface, mp_share_plain) and does not change it.
"""
import os
from pathlib import Path
import subprocess

from . import build_t_m2_prompt as m2
from . import build_t_muse_halves as halves
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_cores import fill

SHAPES = (2048, 12288), (2048, 8192), (4096, 2048)       # columns and rows of the products
SIZES = 2048, 1024, 640                                   # tokens of a piece. The Core ML models take twice as many rows, and the same time for fewer
MOST, LEAST = 4, 256                                      # pieces of a batch in trials, and the tokens from which a product is handed over
START = 768                                               # tokens of a batch from which it is read in pieces. M4 Max: 570 lost 26%, 720 was equal, 820 gained 7%
NAMES = tuple(f"read{n}-{k}x{m}.mlmodelc" for n in SIZES for k, m in SHAPES)
GRAPH, HEADER = "src/models/qwen4exp.cpp", "src/models/models.h"

# ---- libllama

MEMBERS = """
        // MetalPort: the prompt in pieces, see validation/gguf/build_t_qwen4_pieces.py
        struct mp_piece { int64_t at, n; ggml_tensor * x, * pos, * keys, * values, * cells, * pool, * tail, * out; hc_mix mix; bool first, last; };
        struct mp_carry { ggml_tensor * rows = nullptr, * state = nullptr; };
        mp_piece * mp_now = nullptr;                    // the piece that is being built
        std::map<int, mp_carry> mp_carried;             // what a layer hands to the next piece
        std::map<std::pair<ggml_tensor *, ggml_tensor *>, ggml_tensor *> mp_ready;     // products that are in the graph already
        ggml_tensor * mp_product(ggml_tensor * w, ggml_tensor * x, bool early = false);
        ggml_tensor * mp_window(llm_graph_input_rs * inp, ggml_tensor * all, ggml_tensor * x, int64_t n_conv, int64_t channels, int il);
        ggml_tensor * mp_delta(llm_graph_input_rs * inp, ggml_tensor * all, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g, ggml_tensor * b, int il);
        int mp_pieces(llm_graph_input_attn_kv * attn, llm_graph_input_rs * rs, const llama_memory_hybrid_idx_context * mctx_hyb, llm_graph_input_kpool * kpool,
                ggml_tensor * inp_pos, ggml_tensor ** res_hc, int first);
"""

CODE = r"""
// MetalPort: the prompt in pieces, see validation/gguf/build_t_qwen4_pieces.py
static int mp_piece_sizes(int n, int * sizes) {
    static const char * size = std::getenv("MP_READ_PIECE");          // for trials: more pieces of so many tokens
    if (n < @START@ || n > 2*@LARGE@) return 0;
    const int part = size ? std::max((n + @MOST@ - 1)/@MOST@, std::atoi(size)) : ((n + 1)/2 + 63)/64*64;
    int count = 0;
    for (; n > 0; n -= part) sizes[count++] = std::min(n, part);
    return count;
}

ggml_tensor * llama_model_qwen4exp::graph::mp_product(ggml_tensor * w, ggml_tensor * x, bool early) {
    if (const auto it = mp_ready.find({w, x}); it != mp_ready.end()) return it->second;
    ggml_tensor * y = build_lora_mm(w, x);
    if (early) { mp_ready[{w, x}] = y; ggml_build_forward_expand(gf, y); }
    return y;
}

// The rows of the piece before, then those of this one. The last piece stores the end for the next batch.
ggml_tensor * llama_model_qwen4exp::graph::mp_window(llm_graph_input_rs * inp, ggml_tensor * all, ggml_tensor * x, int64_t n_conv, int64_t channels, int il) {
    auto & carry = mp_carried[il];
    const int64_t n = x->ne[1];
    if (mp_now->first) {
        ggml_tensor * rows = build_rs(inp, all, all->ne[0], 1);
        if (cparams.rs_replay) carry.rows = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, rows, channels, all->ne[0]/channels), n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p);
        else carry.rows = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, rows, n_conv, channels)));
    }
    ggml_tensor * both = ggml_concat(ctx0, carry.rows, ggml_view_2d(ctx0, x, channels, n, x->nb[1], 0), 1);
    ggml_tensor * tail = ggml_view_2d(ctx0, both, channels, n_conv, both->nb[1], n*both->nb[1]);
    ggml_build_forward_expand(gf, tail);
    carry.rows = tail;
    ggml_tensor * out = ggml_cont(ctx0, ggml_transpose(ctx0, both));
    if (mp_now->last) {
        const size_t cell = inp->mctx->get_head()*all->nb[1];
        if (cparams.rs_replay) ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, ggml_view_2d(ctx0, all, channels, n_conv, ggml_row_size(all->type, channels), cell)));
        else ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_view_2d(ctx0, out, n_conv, channels, out->nb[1], ggml_row_size(out->type, n)), ggml_view_1d(ctx0, all, n_conv*channels, cell)));
    }
    return out;
}

ggml_tensor * llama_model_qwen4exp::graph::mp_delta(llm_graph_input_rs * inp, ggml_tensor * all, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g, ggml_tensor * b, int il) {
    auto & carry = mp_carried[il];
    const int64_t D = v->ne[0], H = v->ne[1], n = v->ne[2];
    ggml_tensor * pending[3] = {}, * count = nullptr;
    if (mp_now->first) {
        carry.state = ggml_reshape_4d(ctx0, build_rs(inp, all, hparams.n_embd_s(), 1), D, D, H, 1);
        if (cparams.rs_replay) {        // tokens of the last batch that count after all
            const int64_t P = cparams.n_rs_seq + 1;
            const auto gather = [&](ggml_tensor * rows, int64_t a, int64_t b, int64_t c) { return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], 1, nullptr, true), a, b, c, 1); };
            pending[0] = gather(inp->mctx->get_spk_l(il), k->ne[0], k->ne[1], P);
            pending[1] = gather(inp->mctx->get_spv_l(il), D, H, P);
            pending[2] = gather(inp->mctx->get_spgb_l(il), g->ne[0], H, 2*P);
            count = inp->rep_n;
        }
    }
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, carry.state, pending[0], pending[1], pending[2], count, false);
    const size_t row = ggml_row_size(result->type, D);
    ggml_tensor * out = ggml_view_4d(ctx0, result, D, H, n, 1, row, row*H, row*H*n, 0);
    if (mp_now->last) {
        ggml_tensor * state = ggml_view_2d(ctx0, result, hparams.n_embd_s(), 1, ggml_row_size(result->type, hparams.n_embd_s()), row*H*n);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, state, ggml_view_2d(ctx0, all, hparams.n_embd_s(), 1, all->nb[1], inp->mctx->get_head()*all->nb[1])));
    } else carry.state = ggml_view_4d(ctx0, result, D, D, H, 1, row, row*D, row*D*H, row*H*n);
    return out;
}

// Builds the layers from first to the last but one in pieces. Returns the layer that is next.
int llama_model_qwen4exp::graph::mp_pieces(llm_graph_input_attn_kv * attn, llm_graph_input_rs * rs, const llama_memory_hybrid_idx_context * mctx_hyb, llm_graph_input_kpool * kpool,
        ggml_tensor * inp_pos, ggml_tensor ** res_hc, int first) {
    const char * unit = std::getenv("MP_M2_UNIT"), * on = std::getenv("MP_READ_NE");
    int sizes[@MOST@ + 2] = {}, count = mp_piece_sizes(int(n_tokens), sizes);
    const int last = n_layer - 1;
    if (!std::getenv("MP_SHARE") || !unit || std::strcmp(unit, "1") || !on || std::strcmp(on, "1") || count < 2 || !kpool || ubatch.n_seqs != 1 || ubatch.n_seqs_unq != 1 || !cparams.flash_attn ||
        cparams.training || !loras->empty() || !cparams.fused_top_k_mask || !cparams.fused_dsv4_hc_pre || !cparams.fused_dsv4_hc_post || (!cparams.rs_replay && cparams.n_rs_seq) || last <= first) return first;
    for (int il = first; il < last; ++il) if ((il > first && hparams.is_ple(il)) || attn->self_k_rot[il] || attn->self_v_rot[il] || (hparams.is_recr(il) ? !model.layers[il].wqkv_z || !model.layers[il].ssm_beta_alpha_cat : hparams.dsv4_compress_ratios[il] == 0)) return first;
    for (int i = 0; i < count; ++i) if (sizes[i] < 32 || sizes[i] <= int(cparams.n_rs_seq) + 1) return first;
    std::vector<mp_piece> all(count);
    const auto part = [&](ggml_tensor * t, const mp_piece & p) {
        return ggml_n_dims(t) < 2 ? ggml_view_1d(ctx0, t, p.n, p.at*t->nb[0]) : ggml_view_2d(ctx0, t, t->ne[0], p.n, t->nb[1], p.at*t->nb[1]);
    };
    const int64_t kinds = inp_pos->ne[0]/n_tokens;          // positions come as one list for each kind
    ggml_build_forward_expand(gf, *res_hc);
    for (int i = 0; i < count; ++i) {
        auto & p = all[i];
        p.at = i ? all[i - 1].at + all[i - 1].n : 0;
        p.n = sizes[i];
        p.first = i == 0; p.last = i == count - 1;
        // Once for a piece, not in each layer: the scheduler copies every view of an input to the GPU.
        p.pos = ggml_reshape_1d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos, p.n, kinds, n_tokens*inp_pos->nb[0], p.at*inp_pos->nb[0])), p.n*kinds);
        p.keys = part(attn->get_k_idxs(), p);
        p.values = part(attn->get_v_idxs(), p);
        p.cells = part(kpool->k_idxs, p);
        p.pool = part(kpool->pool_mask, p);
        p.tail = part(kpool->tail_idxs, p);
        p.x = ggml_view_3d(ctx0, *res_hc, (*res_hc)->ne[0], (*res_hc)->ne[1], p.n, (*res_hc)->nb[1], (*res_hc)->nb[2], p.at*(*res_hc)->nb[2]);
        ggml_build_forward_expand(gf, p.pos);
    }
    const auto open = [&](mp_piece & p, int il) {
        const auto & l = model.layers[il];
        mp_now = &p;            // the large product first: the others go on beside it
        p.mix = build_hc_mix(p.x, l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, l.hc_attn_inject, l.hc_attn_down_inject, il);
        ggml_build_forward_expand(gf, p.mix.cur);
        if (hparams.is_recr(il)) for (auto * w : {l.wqkv_z, l.ssm_beta_alpha_cat}) mp_product(w, p.mix.cur, true);
        else for (auto * w : {l.wq, l.wk, l.wv}) mp_product(w, p.mix.cur, true);
    };
    const auto middle = [&](mp_piece & p, int il) {
        mp_now = &p;
        if (hparams.is_recr(il)) p.out = build_layer_attn_linear(rs, p.mix.cur, il);
        else {
            llm_graph_input_kpool mine = *kpool;
            mine.k_idxs = p.cells; mine.pool_mask = p.pool; mine.tail_idxs = p.tail;
            p.out = build_layer_attn(attn, mctx_hyb, &mine, p.mix.cur, p.pos, il);
        }
        ggml_build_forward_expand(gf, p.out);
    };
    const auto close = [&](mp_piece & p, int il) {
        const auto & l = model.layers[il];
        mp_now = &p;
        ggml_tensor * x = build_hc_combine(p.x, p.out, p.mix.inject, il);
        hc_mix mix = build_hc_mix(x, l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject, l.hc_ffn_down_inject, il);
        ggml_tensor * out = build_layer_ffn(mix.cur, il);
        cb(out, "ffn_out", il);
        p.x = build_cvec(build_hc_combine(x, out, mix.inject, il), il);
        cb(p.x, "l_last", il);
        ggml_build_forward_expand(gf, p.x);
    };
    const int steps = (last - first)*count, late = std::min(count, 3);
    for (int t = 0; t < steps + late; ++t) {
        if (t >= late) close(all[(t - late)%count], first + (t - late)/count);
        if (count == 2 && t >= 1 && t - 1 < steps) middle(all[(t - 1)%count], first + (t - 1)/count);
        if (t < steps) {
            const int il = first + t/count;
            open(all[t%count], il);
            // For a draft model: what this layer's attention reads.
            if (t%count == count - 1 && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                ggml_tensor * whole = all[0].mix.cur;
                for (int i = 1; i < count; ++i) whole = ggml_concat(ctx0, whole, all[i].mix.cur, 1);
                ggml_build_forward_expand(gf, res->t_layer_inp[il] = whole);
            }
        }
        if (count > 2 && t >= 1 && t - 1 < steps) middle(all[(t - 1)%count], first + (t - 1)/count);
    }
    mp_now = nullptr;
    *res_hc = all[0].x;
    for (int i = 1; i < count; ++i) *res_hc = ggml_concat(ctx0, *res_hc, all[i].x, 2);
    ggml_build_forward_expand(gf, *res_hc);
    return last;
}
"""


def _inside(text, start, change):
    """Changes one function only."""
    at = text.index(start)
    end = text.index("\n}\n", at) + 3
    return text[:at] + change(text[at:end]) + text[end:]


def graph(text):
    """The graph of Qwen4 after build_replay_prune and build_t_qwen4_draft."""
    name = "llama_model_qwen4exp::graph::"
    text = replace_once(text, "    for (int il = 0; il < n_layer; ++il) {\n        if (hparams.is_ple(il)) {\n            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);\n        }\n",
                        """    // The pieces start after the last layer with per-layer embeddings.
    int mp_first = 0;
    for (int il = 0; il < n_layer; ++il) if (hparams.is_ple(il)) mp_first = il;
    for (int il = 0; il < n_layer; ++il) {
        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }
        if (il == mp_first) {
            const int next = mp_pieces(inp->get_attn(), inp->get_recr(), mctx_hyb, inp_kpool, inp_pos, &res_hc, il);
            if (next > il) { il = next - 1; continue; }
        }
""")

    def linear(f):
        f = replace_once(f, "const int64_t n_seq_tokens = ubatch.n_seq_tokens;", "const int64_t n_seq_tokens = cur->ne[1]/n_seqs;")
        f = replace_once(f, "    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);\n", "")
        f = replace_once(f, "build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur)", "mp_product(model.layers[il].ssm_beta_alpha_cat, cur)")
        f = replace_once(f, "ggml_tensor * conv_input = build_conv_state_at(", "ggml_tensor * conv_input = mp_now ? mp_window(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il) : build_conv_state_at(")
        f = replace_once(f, "    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);\n    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);\n    cb(state, \"state_predelta\", il);\n",
                         "    ggml_tensor * state = nullptr;\n    if (!mp_now) {\n        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);\n        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);\n        cb(state, \"state_predelta\", il);\n    }\n")
        return replace_once(f, "ggml_tensor * output = build_recurrent_attn(", "ggml_tensor * output = mp_now ? mp_delta(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, il) : build_recurrent_attn(")

    def qkvz(f):
        f = replace_once(f, "const int64_t n_seq_tokens = ubatch.n_seq_tokens;", "const int64_t n_seq_tokens = input->ne[1]/n_seqs;")
        return replace_once(f, "build_lora_mm(model.layers[il].wqkv_z, input)", "mp_product(model.layers[il].wqkv_z, input)")

    def attention(f):
        for w in ("wq", "wk", "wv"):
            f = replace_once(f, f"build_lora_mm(model.layers[il].{w}, cur)", f"mp_product(model.layers[il].{w}, cur)")
        return replace_once(f, "    const int64_t n_embd_head = hparams.n_embd_head_v();\n", "    const int64_t n_embd_head = hparams.n_embd_head_v(), n_tokens = cur->ne[1];\n")

    def selection(f):
        return replace_once(f, "    const int64_t idx_dim = hparams.indexer_head_size;\n", "    const int64_t idx_dim = hparams.indexer_head_size, n_tokens = cur->ne[1];\n")

    def dense(f):
        f = replace_once(f, "const auto & k_idxs = inp->get_k_idxs();", "ggml_tensor * k_idxs = mp_now ? mp_now->keys : inp->get_k_idxs();")
        return replace_once(f, "const auto & v_idxs = inp->get_v_idxs();", "ggml_tensor * v_idxs = mp_now ? mp_now->values : inp->get_v_idxs();")

    for start, change in ((f"ggml_tensor * {name}build_layer_attn_linear(", linear), (f"std::pair<ggml_tensor *, ggml_tensor *> {name}build_qkvz(", qkvz), (f"ggml_tensor * {name}build_layer_attn(", attention),
                          (f"ggml_tensor * {name}build_qsa_sel(", selection), (f"ggml_tensor * {name}build_attn_qsa(", dense)):
        text = _inside(text, start, change)
    return text + fill(CODE, LARGE=SIZES[0], START=START, MOST=MOST)


def header(text):
    """Declares the new functions, and gives the graph room for the nodes of all pieces."""
    at = text.index("struct llama_model_qwen4exp ")
    end = text.index("\n};\n", at)
    mine = text[at:end]
    mark = "        // returns pair of qkv, z\n        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(\n                    ggml_tensor * input,\n                            int   il);\n"
    mine = replace_once(mine, mark, mark + MEMBERS)
    mine = replace_once(mine, "graph_nodes_per_tensor() const override { return 32; }", "graph_nodes_per_tensor() const override { return 64; }")
    return text[:at] + mine + text[end:]


# ---- Metal

DECLARE = """
// MetalPort: Qwen4's dense products on the Neural Engine, see validation/gguf/build_t_qwen4_pieces.py. 
struct mp_read_area { void * codes, * steps, * weights, * scales, * sums; int kind, size, inputs, matrix, result; };
enum { MP_READ_KINDS = 3, MP_READ_SIZES = 3, MP_READ_INPUTS = 3, MP_READ_MATRICES = 3, MP_READ_RESULTS = 3 };
void mp_read_warm(void);        // loads the models in the background
bool mp_read_open(ggml_metal_encoder_t encoder, int columns, int rows, int tokens, struct mp_read_area * area);
bool mp_read_place(ggml_metal_encoder_t encoder, struct mp_read_area * area);      // fills in the buffers of area's inputs, matrix and result
void mp_read_run(const void * area);
"""
_plan = replace_once(halves._plan, '@"%s/%dx%d%s.mlmodelc", folder, columns, rows, like ? "-small" : ""]', '@"%s/read%d-%dx%d.mlmodelc", folder, tokens, columns, rows]')
DEVICE_CODE = r"""
// MetalPort: Qwen4's dense products on the Neural Engine, see validation/gguf/build_t_qwen4_pieces.py
static const int mp_read_shapes[MP_READ_KINDS][2] = {@SHAPES@}, mp_read_sizes[MP_READ_SIZES] = {@SIZES@};
static struct mp_read_side {
    bool ready, cpu; int columns, rows, lines; MLModel * model;       // lines: two for a token
    struct mp_share_memory inputs[MP_READ_INPUTS], results[MP_READ_RESULTS];
} mp_read_sides[MP_READ_KINDS][MP_READ_SIZES];
static struct mp_share_memory mp_read_matrices[MP_READ_KINDS][MP_READ_MATRICES];       // all sizes use the same weights
static bool mp_read_load(struct mp_read_side * s, int columns, int rows, int tokens, const char * folder) {
    if (@available(macOS 26, *)) {
""" + _plan + r"""        NSArray<NSNumber *> * y = s->model.modelDescription.outputDescriptionsByName[@"y"].multiArrayConstraint.shape;
        s->columns = columns; s->rows = rows; s->lines = 2*tokens;
        if (w.count != 2 || x.count != 2 || y.count != 2 || w[0].intValue != rows || w[1].intValue != columns || x[0].intValue != s->lines || x[1].intValue != columns || y[0].intValue != s->lines || y[1].intValue != rows) return false;
        return true;
    }
    return false;
}
// One product with any numbers: the Neural Engine loads a model at its first product.
static bool mp_read_try(struct mp_read_side * s) {
    NSError * error = nil;
    NSMutableDictionary * in = [NSMutableDictionary dictionary];
    for (NSString * name in @[@"x", @"w"]) {
        MLMultiArrayConstraint * c = s->model.modelDescription.inputDescriptionsByName[name].multiArrayConstraint;
        MLMultiArray * a = [[[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:&error] autorelease];
        if (!a) return false;
        in[name] = a;
    }
    MLDictionaryFeatureProvider * all = [[[MLDictionaryFeatureProvider alloc] initWithDictionary:in error:&error] autorelease];
    return all && [s->model predictionFromFeatures:all error:&error];
}
static const char * mp_read_folder(void) {
    static const char * folder;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ const char * on = getenv("MP_READ_NE"); if (on && !strcmp(on, "1")) folder = getenv("MP_SHARE"); });
    return folder;
}
// Called when a context is made, so the models are there before the first prompt. macOS compiles them at their first use on a Mac, which takes seconds.
// Until one is ready the GPU does its products. MP_FIRST=2 waits for all of them, for tests.
void mp_read_warm(void) {
    static dispatch_once_t once;
    const char * folder = mp_read_folder();
    if (folder) dispatch_once(&once, ^{
        dispatch_queue_t queue = dispatch_queue_create("mp-read", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
        for (int size = MP_READ_SIZES - 1; size >= 0; --size) for (int kind = 0; kind < MP_READ_KINDS; ++kind) dispatch_async(queue, ^{ @autoreleasepool {
            struct mp_read_side * s = &mp_read_sides[kind][size];
            const int columns = mp_read_shapes[kind][0], rows = mp_read_shapes[kind][1];
            const bool ready = mp_read_load(s, columns, rows, mp_read_sizes[size], folder) && (s->cpu || mp_read_try(s));
            if (!ready) fprintf(stderr, "MetalPort: no Neural Engine for products of %d x %d and %d tokens, the GPU does them\n", columns, rows, mp_read_sizes[size]);
            __atomic_store_n(&s->ready, ready, __ATOMIC_RELEASE);
        } });
        const char * wait = getenv("MP_FIRST");
        if (wait && atoi(wait) == 2) dispatch_sync(queue, ^{});
    });
}
bool mp_read_open(ggml_metal_encoder_t encoder, int columns, int rows, int tokens, struct mp_read_area * area) {
    (void) encoder;
    if (!mp_read_folder() || mp_share_off || tokens < @LEAST@ || tokens > mp_read_sizes[0]) return false;
    for (int kind = 0; kind < MP_READ_KINDS; ++kind) if (mp_read_shapes[kind][0] == columns && mp_read_shapes[kind][1] == rows) for (int size = MP_READ_SIZES - 1; size >= 0; --size) {
        if (tokens > mp_read_sizes[size]) continue;
        struct mp_read_side * s = &mp_read_sides[kind][size];
        if (!__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE)) continue;
        area->kind = kind; area->size = size;
        return true;
    }
    return false;
}
static bool mp_read_memory(struct mp_share_memory * m, id<MTLDevice> device, int lines, int values, bool bytes, size_t more) {
    if (m->array) return true;
    @autoreleasepool {
        if (!m->more && more) m->more = [device newBufferWithLength:more options:MTLResourceStorageModePrivate];
        m->array = m->more || !more ? mp_share_surface(device, lines, values, bytes, &m->buffer, &m->base) : nil;
    }
    return m->array != nil;
}
bool mp_read_place(ggml_metal_encoder_t encoder, struct mp_read_area * a) {
    struct mp_read_side * s = &mp_read_sides[a->kind][a->size];
    struct mp_share_memory * x = &s->inputs[a->inputs], * w = &mp_read_matrices[a->kind][a->matrix], * y = &s->results[a->result];
    id<MTLDevice> device = encoder->cmd.device;
    if (!mp_read_memory(x, device, s->lines, s->columns, true, (size_t) s->lines*4) || !mp_read_memory(w, device, s->rows, s->columns, true, (size_t) s->rows*4) ||
        !mp_read_memory(y, device, s->lines, s->rows, false, 0)) return false;
    a->codes = x->buffer; a->steps = x->more; a->weights = w->buffer; a->scales = w->more; a->sums = y->buffer;
    return true;
}
void mp_read_run(const void * raw) {
    const struct mp_read_area * a = raw;
    struct mp_read_side * s = &mp_read_sides[a->kind][a->size];
    const struct mp_share_memory * x = &s->inputs[a->inputs], * w = &mp_read_matrices[a->kind][a->matrix], * y = &s->results[a->result];
    const double from = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
    bool good = false;
    if (!s->cpu && !mp_share_off) @autoreleasepool {
        NSError * error = nil;
        MLDictionaryFeatureProvider * in = [[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x->array, @"w": w->array} error:&error] autorelease];
        MLPredictionOptions * to = [[MLPredictionOptions new] autorelease];
        to.outputBackings = @{@"y": y->array};
        id<MLFeatureProvider> r = in ? [s->model predictionFromFeatures:in options:to error:&error] : nil;
        good = r && [r featureValueForName:@"y"].multiArrayValue.pixelBuffer == y->array.pixelBuffer;
        if (!good) { mp_share_off = true; fprintf(stderr, "MetalPort: the Neural Engine failed, prompts stay on the GPU\n"); }
    }
    if (!good) mp_share_plain(s->columns, s->rows, s->lines, x->base, w->base, y->base);
    if (mp_share_traced()) fprintf(stderr, "MPTRACE READ %d %d %d %s %.3f %.3f\n", s->columns, s->rows, s->lines/2, good ? "NE" : "CPU", from, clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6);
}
"""

HOST_CODE = r"""
// MetalPort: Qwen4's dense products on the Neural Engine, see validation/gguf/build_t_qwen4_pieces.py. One product that is under way.
struct mp_read_work {
    const ggml_tensor * op; mp_read_area a; int K, M, N; uint64_t value;
    void run(ggml_metal_op_t ctx, const char * name, std::initializer_list<ggml_metal_buffer_id> b, int g0, int g1) const {
        auto enc = ctx->enc;
        int dims[4] = {K, M, N, 0}, i = 1;
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, name));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        for (const auto & v : b) ggml_metal_encoder_set_buffer(enc, v, i++);
        ggml_metal_encoder_dispatch_threadgroups(enc, g0, g1, 1, 32, 1, 1);
    }
    void prepare(ggml_metal_op_t ctx, bool inputs, bool matrix) const {
        ggml_metal_encoder_memory_barrier(ctx->enc);
        if (matrix) run(ctx, op->src[0]->type == GGML_TYPE_Q5_K ? "kernel_mp_read_unpack_q5_K" : "kernel_mp_read_unpack_q8_0", {ggml_metal_get_buffer_id(op->src[0]), {a.scales, 0}, {a.weights, 0}}, M, 1);
        if (inputs) run(ctx, "kernel_mp_read_inputs", {ggml_metal_get_buffer_id(op->src[1]), {a.codes, 0}, {a.steps, 0}}, N, 1);
    }
    void finish(ggml_metal_op_t ctx) const { run(ctx, "kernel_mp_read_add", {{a.steps, 0}, {a.scales, 0}, {a.sums, 0}, ggml_metal_get_buffer_id(op)}, M/256, N); }
};
// Only the thread that encodes a whole graph in order gets here, and starts afresh with every graph.
static struct mp_read_state {
    uint64_t graph = 0, turn = 0, seen = 0;
    std::vector<mp_read_work> open;
    struct place { const void * key = nullptr; uint64_t used = 0; } inputs[MP_READ_KINDS][MP_READ_SIZES][MP_READ_INPUTS], matrices[MP_READ_KINDS][MP_READ_MATRICES];
} mp_read_all;
// Is the prompt read in pieces? Then the same weights are used again. A graph is encoded in parts: seen is the last one that was found to be in pieces.
static bool mp_read_pieces(ggml_metal_op_t ctx, const ggml_tensor * op) {
    if (mp_read_all.seen == mp_pair_graph()) return true;
    int uses = 0;
    for (int i = 0; i < ctx->n_nodes() && uses < 2; ++i) uses += ctx->node(i)->op == GGML_OP_MUL_MAT && ctx->node(i)->src[0] == op->src[0];
    if (uses > 1) mp_read_all.seen = mp_pair_graph();
    return uses > 1;
}
static void mp_read_join(ggml_metal_op_t ctx, size_t count) {
    auto & open = mp_read_all.open;
    if (!count) return;
    mp_pair_join_at(ctx->enc, open[count - 1].value);
    for (size_t i = 0; i < count; ++i) open[i].finish(ctx);
    open.erase(open.begin(), open.begin() + count);
    ggml_metal_op_concurrency_reset(ctx);
}
// A product with the shape and the weights of those that are handed over.
static bool mp_read_large(const ggml_tensor * t) {
    static const int shapes[][2] = {@SHAPES@};
    if (t->op != GGML_OP_MUL_MAT || t->src[0]->op != GGML_OP_NONE || (t->src[0]->type != GGML_TYPE_Q5_K && t->src[0]->type != GGML_TYPE_Q8_0) || t->src[1]->ne[1] < @LEAST@) return false;
    for (const auto & s : shapes) if (t->src[0]->ne[0] == s[0] && t->src[0]->ne[1] == s[1]) return true;
    return false;
}
static bool mp_read_needs(const ggml_tensor * node, const ggml_tensor * product) {
    bool apart = node != product && mp_apart(node, product);
    for (const auto * src : node->src) apart = apart && (!src || mp_apart(src, product));
    return !apart;
}
// Before a node is encoded: everything that it, or a node calculated with it, reads or writes has to be complete. Some kernels take a few nodes together,
// but none goes on past a product that is handed over: without this limit the opening of a piece waited for the output product of the other one.
static void mp_read_settle(ggml_metal_op_t ctx, int idx) {
    auto & open = mp_read_all.open;
    if (open.empty()) return;
    if (mp_read_all.graph != mp_pair_graph()) { open.clear(); return; }
    const bool large = mp_read_large(ctx->node(idx));       // goes with products of the same input at most
    size_t need = 0;
    for (int j = idx; j < std::min(idx + 12, ctx->n_nodes()); ++j) {
        const auto * node = ctx->node(j);
        if (j > idx && mp_read_large(node)) break;
        if (j > idx && large && (node->op != GGML_OP_MUL_MAT || node->src[1] != ctx->node(idx)->src[1])) break;
        for (size_t i = need; i < open.size(); ++i) if (node != open[i].op && mp_read_needs(node, open[i].op)) need = i + 1;
    }
    mp_read_join(ctx, need);
}
// After it: did the nodes calculated with it need a product that is still under way? Then the result would be wrong.
static void mp_read_check(ggml_metal_op_t ctx, int idx, int count) {
    const auto & all = mp_read_all;
    if (all.open.empty() || all.graph != mp_pair_graph()) return;
    for (int j = idx + 1; j < idx + count; ++j) for (const auto & work : all.open)
        if (mp_read_needs(ctx->node(j), work.op)) GGML_ABORT("MetalPort: %s was calculated before its input from the Neural Engine", ctx->node(j)->name);
}
// Hands a product to the Neural Engine. Returns whether it did.
static bool mp_read_begin(ggml_metal_op_t ctx, int idx) {
    const auto * op = ctx->node(idx), * w = op->src[0], * x = op->src[1];
    if (!mp_pair_ready() || !mp_m2_chip(ggml_metal_device_get_props(ctx->dev)) || (w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q8_0) || w->op != GGML_OP_NONE || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        op->view_src || op->src[2] || ggml_get_src_scale(op, 0) || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED || uintptr_t(x->data) % 16 || uintptr_t(op->data) % 16) return false;
    mp_read_work work = { op, {}, int(w->ne[0]), int(w->ne[1]), int(x->ne[1]), 0 };
    if (work.N < @LEAST@ || !mp_read_pieces(ctx, op) || !mp_read_open(ctx->enc, work.K, work.M, work.N, &work.a)) return false;
    for (const char * name : {"kernel_mp_read_unpack_q5_K", "kernel_mp_read_unpack_q8_0", "kernel_mp_read_inputs", "kernel_mp_read_add"})
        if (!mp_late_pipeline(ctx, name).pipeline) return false;
    auto & all = mp_read_all;
    if (all.graph != mp_pair_graph()) { const auto seen = all.seen; all = {}; all.graph = mp_pair_graph(); all.seen = seen; }
    auto & a = work.a;
    bool inputs = true, matrix = true;
    const auto pick = [&](mp_read_state::place * places, int count, const void * key, int mp_read_area::* mine, bool sizes, bool & fresh) {
        ++all.turn;
        for (int i = 0; i < count; ++i) if (places[i].key == key) { places[i].used = all.turn; fresh = false; return i; }
        int oldest = 0;
        for (int i = 1; i < count; ++i) if (places[i].used < places[oldest].used) oldest = i;
        size_t need = 0;
        for (size_t i = 0; i < all.open.size(); ++i) if (all.open[i].a.kind == a.kind && (!sizes || all.open[i].a.size == a.size) && all.open[i].a.*mine == oldest) need = i + 1;
        mp_read_join(ctx, need);
        places[oldest] = {key, all.turn};
        return oldest;
    };
    a.inputs = pick(all.inputs[a.kind][a.size], MP_READ_INPUTS, op, &mp_read_area::inputs, true, inputs);
    a.matrix = pick(all.matrices[a.kind], MP_READ_MATRICES, w->data, &mp_read_area::matrix, false, matrix);
    for (;;) {
        for (a.result = 0; a.result < MP_READ_RESULTS; ++a.result)
            if (std::none_of(all.open.begin(), all.open.end(), [&](const mp_read_work & o) { return o.a.kind == a.kind && o.a.size == a.size && o.a.result == a.result; })) break;
        if (a.result < MP_READ_RESULTS) break;
        mp_read_join(ctx, 1);
    }
    if (!mp_read_place(ctx->enc, &a)) { all.inputs[a.kind][a.size][a.inputs] = {}; all.matrices[a.kind][a.matrix] = {}; return false; }
    work.prepare(ctx, inputs, matrix);
    mp_pair_start(ctx->enc, mp_read_run, &a, sizeof(a));
    ggml_metal_op_concurrency_reset(ctx);
    work.value = mp_pair_now();
    all.open.push_back(work);
    return true;
}
"""
KERNELS = r"""
#ifndef GGML_METAL_HAS_TENSOR
// A row of weights as INT8 with one scale, in the order of kernel_mp_apart_inputs: the two halves of 64 columns take turns.
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void kernel_mp_read_unpack(constant mp_share_args & a [[buffer(0)]], device const block_q * w [[buffer(1)]], device float * scales [[buffer(2)]],
        device char4 * out [[buffer(3)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int sixteens = a.K/16;
    w += ulong(row)*(sixteens/nl);
    half top = 0;
    half4x4 v;
    for (int i = lane; i < sixteens; i += 32) {
        dequantize_func(w + i/nl, i%nl, v);
        FOR_UNROLL (short j = 0; j < 4; ++j) { const half4 b = abs(v[j]); top = max(top, max(max(b.x, b.y), max(b.z, b.w))); }
    }
    const float scale = max(float(simd_max(top)), 1e-30f)/127, more = 1/scale;
    if (lane == 0) scales[row] = scale;
    out += ulong(row)*(a.K/4);
    for (int i = lane; i < sixteens/2; i += 32) {       // columns c to c + 15 and c + 32 to c + 47
        const int c = i/2*4 + i%2;
        half4x4 u;
        dequantize_func(w + c/nl, c%nl, v);
        dequantize_func(w + (c + 2)/nl, (c + 2)%nl, u);
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            const char4 p = char4(clamp(rint(float4(v[j])*more), -127.f, 127.f)), q = char4(clamp(rint(float4(u[j])*more), -127.f, 127.f));
            out[8*i + 2*j]     = char4(p.x, q.x, p.y, q.y);
            out[8*i + 2*j + 1] = char4(p.z, q.z, p.w, q.w);
        }
    }
}
template [[host_name("kernel_mp_read_unpack_q5_K")]] kernel decltype(kernel_mp_read_unpack<block_q5_K, QK_NL, dequantize_q5_K>) kernel_mp_read_unpack<block_q5_K, QK_NL, dequantize_q5_K>;
template [[host_name("kernel_mp_read_unpack_q8_0")]] kernel decltype(kernel_mp_read_unpack<block_q8_0, 2, dequantize_q8_0>) kernel_mp_read_unpack<block_q8_0, 2, dequantize_q8_0>;
// A token as numbers of 15 bits with one scale: a line with the high parts and one with the low parts, in the same order.
kernel void kernel_mp_read_inputs(constant mp_share_args & a [[buffer(0)]], device const float * x [[buffer(1)]], device char2 * out [[buffer(2)]],
        device float * steps [[buffer(3)]], uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int groups = a.K/64;
    x += ulong(n)*a.K + lane;
    device char2 * high = out + ulong(2*n)*(a.K/2) + lane, * low = high + a.K/2;
    float top = 0;
    for (int g = 0; g < groups; ++g) top = max(top, max(abs(x[64*g]), abs(x[64*g + 32])));
    const float step = max(simd_max(top), 1e-30f)/16256, more = 1/step;
    for (int g = 0; g < groups; ++g) {
        const float2 v = clamp(rint(float2(x[64*g], x[64*g + 32])*more), -16256.f, 16256.f), h = rint(v/128);
        high[32*g] = char2(h);
        low[32*g]  = char2(v - 128*h);
    }
    if (lane == 0) steps[n] = step;
}
// Both sums of a token, which come times 2^-15. One SIMD group for 256 rows.
kernel void kernel_mp_read_add(constant mp_share_args & a [[buffer(0)]], device const float * steps [[buffer(1)]], device const float4 * scales [[buffer(2)]],
        device const half4 * sums [[buffer(3)]], device float4 * dst [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float step = steps[tg.y]*32768;
    device const half4 * high = sums + ulong(2*tg.y)*(a.M/4), * low = high + a.M/4;
    dst += ulong(tg.y)*(a.M/4);
    for (int i = tg.x*64 + lane; i < int(tg.x*64 + 64); i += 32) dst[i] = (float4(high[i])*128 + float4(low[i]))*step*scales[i];
}
#endif
"""
ORDER_CODE = """// Qwen4 in pieces: its products for the Neural Engine divide the graph, and nodes change places only between two of them. Else those that wait for
// a product would come right after it.
static bool mp_read_mark(const ggml_tensor * t) {
    static const int shapes[][2] = {@SHAPES@};
    if (t->op != GGML_OP_MUL_MAT || t->src[0]->op != GGML_OP_NONE || (t->src[0]->type != GGML_TYPE_Q5_K && t->src[0]->type != GGML_TYPE_Q8_0) || t->src[1]->ne[1] < @LEAST@) return false;
    for (const auto & s : shapes) if (t->src[0]->ne[0] == s[0] && t->src[0]->ne[1] == s[1]) return true;
    return false;
}
static bool mp_read_in_pieces(const ggml_cgraph * gf) {
    static const char * on = std::getenv("MP_READ_NE");
    if (!on || !std::getenv("MP_SHARE")) return false;
    std::vector<const ggml_tensor *> seen;
    for (int i = 0; i < gf->n_nodes; ++i) if (mp_read_mark(gf->nodes[i])) {
        for (const auto * w : seen) if (w == gf->nodes[i]->src[0]) return true;
        seen.push_back(gf->nodes[i]->src[0]);
    }
    return false;
}
"""
ORDER_OLD = "    const auto order = ggml_metal_graph_optimize_reorder(nodes);\n"
ORDER_NEW = """    std::vector<int> order;
    if (known.yes() && mp_read_in_pieces(gf)) {
        for (size_t from = 0; from < nodes.size();) {
            size_t to = from;
            while (to < nodes.size() && !mp_read_mark(nodes[to].node)) ++to;
            if (to > from) for (const int i : ggml_metal_graph_optimize_reorder({nodes.begin() + from, nodes.begin() + to})) order.push_back(int(from) + i);
            for (from = to; from < nodes.size() && mp_read_mark(nodes[from].node); ++from) order.push_back(int(from));
        }
    } else order = ggml_metal_graph_optimize_reorder(nodes);
"""


def metal(src):
    src = dict(src)
    shapes = ", ".join("{%d, %d}" % s for s in SHAPES)
    host = src[HOST]
    mark = "// Neighbours with the same input: all are prepared, then all are calculated. Returns the number of nodes, or 0.\n"
    host = replace_once(host, mark, fill(HOST_CODE, SHAPES=shapes, LEAST=LEAST) + mark)
    host = replace_once(host, "        if (mp_slim_encode(ctx, op)) return 1;\n", "        if (mp_read_begin(ctx, idx)) return 1;\n        if (mp_slim_encode(ctx, op)) return 1;\n")
    host = replace_once(host, "\n    mp_share_settle(ctx, idx);\n", "\n    mp_share_settle(ctx, idx);\n    mp_read_settle(ctx, idx);\n")
    host = replace_once(host, "struct ggml_metal_op {\n", "static void mp_read_settle(ggml_metal_op_t ctx, int idx);\nstatic void mp_read_check(ggml_metal_op_t ctx, int idx, int count);\nstruct ggml_metal_op {\n")
    host = replace_once(host, "    if (idx + res > ctx->n_nodes()) {\n        GGML_ABORT(\"fusion error", "    mp_read_check(ctx, idx, res);\n    if (idx + res > ctx->n_nodes()) {\n        GGML_ABORT(\"fusion error")
    src[HOST] = host
    src[MATMUL] += KERNELS
    mark = "void mp_pair_join (ggml_metal_encoder_t encoder);\n"
    src[m2.DEVICE_H] = replace_once(src[m2.DEVICE_H], mark, mark + DECLARE)
    src[m2.DEVICE] += fill(DEVICE_CODE, SHAPES=shapes, SIZES=", ".join(map(str, SIZES)), LEAST=LEAST)
    mark = 'ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {\n    GGML_LOG_INFO("%s: allocating\\n", __func__);\n'
    src["ggml-metal-context.m"] = replace_once(src["ggml-metal-context.m"], mark, mark + "    mp_read_warm();\n")
    order = src[halves.ORDER]
    mark = "void ggml_graph_optimize(ggml_cgraph * gf) {\n"
    order = replace_once(order, mark, fill(ORDER_CODE, SHAPES=shapes, LEAST=LEAST) + mark)
    src[halves.ORDER] = replace_once(order, ORDER_OLD, ORDER_NEW)
    return src


def sources(before):
    """The changed files of llama.cpp itself, for build_replay_prune, on top of the changes that others make."""
    after = dict(before)
    for name, change in ((GRAPH, graph), (HEADER, header)):
        first = before.get(name, lambda text: text)
        after[name] = lambda text, first=first, change=change: change(first(text))
    return after


def models(folder, tool):
    """Adds the Core ML models to the folder for MP_SHARE. tool is a folder for the program that writes them. Run it on the Mac that will use them."""
    folder, tool = Path(folder).resolve(), Path(tool).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        tokens, shape = name[4:].split(".")[0].split("-")
        env = {**os.environ, "MP_SHAPE": shape.replace("x", ","), "MP_TOKENS": str(2*int(tokens)), "MP_PART": "2048", "MP_KEEP": str(folder / name), "MP_RUNS": "60"}
        print(subprocess.run([tool / "t_muse_ane", tool, "pack"], env=env, check=True, text=True, capture_output=True).stdout, end="")
