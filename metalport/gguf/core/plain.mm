// The plain way of every part, see plain.metal. Last in the list, for every chip and 1 to 16 rows.
#include "qwen4.h"

namespace core {
namespace {

struct Product { uint32_t inputs, from, to; };
constexpr MTLSize LANES = {32, 1, 1};
MTLSize groups(int64_t a, int b = 1) { return MTLSizeMake(size_t(a), size_t(b), 1); }
void product(Encoder & e, const char * name, const Tensor & w, Span x, int from, Span out, int to, int rows) {
    e.step(name, ("plain_product_" + w.type).c_str(), {w.data, x, out}, groups(w.ne[1], rows), LANES, Product{uint32_t(w.ne[0]), uint32_t(from), uint32_t(to)});
}
struct Pieces {                                     // of scratch, in values of 4 bytes
    Span at;
    Span operator()(int n) { const Span s = at; at = at + (size_t(n)*4 + 255)/256*256; return s; }
};

// The two products and the mean, shared by mix and last.
void mix(Encoder & e, const Places & p, int rows, const Tensor & norm, const Tensor & down, const Tensor & up, bool amounts) {
    Pieces piece{p.scratch};
    const int all = STREAMS*WIDTH, outputs = int(down.ne[1]);
    const Span normed = piece(rows*all), raw = piece(rows*outputs), low = piece(rows*LOW), gate = piece(rows*all), unused = piece(1);
    e.step("mix.norm", "plain_mix_norm", {p.streams, p.owed, p.amount, norm.data, p.added, normed}, groups(STREAMS, rows), LANES);
    e.wait();
    product(e, "mix.down", down, normed, all, raw, outputs, rows);
    e.wait();
    e.step("mix.low", "plain_mix_low", {raw, low, amounts ? p.next : unused}, groups(rows), LANES, uint32_t(outputs));
    e.wait();
    product(e, "mix.up", up, low, LOW, gate, all, rows);
    e.wait();
    e.step("mix.gate", "plain_mix_gate", {normed, gate, p.input, p.input16.buffer ? p.input16 : unused}, groups(rows), LANES, uint32_t(p.input16.buffer != nil));
}
bool always(const Chip &, const Layer &) { return true; }

Register r_mix({"mix", "mix.plain", false, 1, ROWS, false, {}, {"plain_mix_norm", "plain_product_Q8_0", "plain_mix_low", "plain_product_Q6_K", "plain_mix_gate"}, always,
    [](Encoder & e, const Layer & l, const Places & p, int rows) {
        const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
        mix(e, p, rows, l[(n + "norm").c_str()], l[(n + "down_inject").c_str()], l[(n + "up").c_str()], true);
    }, 1e-4});

Register r_delta({"delta", "delta.plain", false, 1, ROWS, false, {}, {"plain_product_Q5_K", "plain_product_Q8_0", "plain_delta_window", "plain_delta_heads", "plain_delta_gates", "plain_delta_state", "plain_delta_gate",
    "plain_delta_front"}, always,
    [](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const int all = CHANNELS + VALUES*HEAD, now = p.turn, old = 1 - now;
        const Span qkvz = piece(rows*all), ba = piece(rows*2*VALUES), q = piece(rows*KEYS*HEAD), out = piece(rows*VALUES*HEAD), gated = piece(rows*VALUES*HEAD);
        const Keep & k = l.keep;
        product(e, "delta.input", l["attn_qkv_gate"], p.input, WIDTH, qkvz, all, rows);
        product(e, "delta.ba", l["ssm_beta_alpha"], p.input, WIDTH, ba, 2*VALUES, rows);
        e.wait();
        e.step("delta.window", "plain_delta_window", {qkvz, k.window[old], k.window[now]}, groups(CHANNELS/256, WINDOW + rows), LANES);
        e.step("delta.gates", "plain_delta_gates", {ba, l["ssm_dt"].data, l["ssm_a"].data, k.gates[now]}, groups(rows), LANES, uint32_t(ROWS));
        e.wait();
        e.step("delta.heads", "plain_delta_heads", {k.window[now], l["ssm_conv1d"].data, q, k.keys[now], k.values[now]}, groups(CHANNELS/HEAD, rows), LANES);
        e.wait();
        e.step("delta.state", "plain_delta_state", {k.state[old], k.keys[old], k.values[old], k.gates[old], q, k.keys[now], k.values[now], k.gates[now], k.state[now], out}, groups(VALUES), MTLSizeMake(HEAD, 1, 1),
            uint32_t(ROWS));
        e.step("delta.front", "plain_delta_front", {k.window[now]}, groups(CHANNELS/256), LANES);
        e.wait();
        e.step("delta.gate", "plain_delta_gate", {out, l["ssm_norm"].data, qkvz, gated}, groups(VALUES, rows), LANES);
        e.wait();
        product(e, "delta.output", l["ssm_out"], gated, VALUES*HEAD, p.owed, WIDTH, rows);
    }, 1e-4});

// Without choosing blocks, so up to 2,048 tokens. The index keys are stored, but not their means.
Register r_attention({"attention", "attention.plain", false, 1, ROWS, false, {}, {"plain_product_Q8_0", "plain_product_BF16", "plain_attention_query", "plain_attention_store", "plain_attention"}, always,
    [](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const int two = QUERIES*2*WIDE, one = SHARED*WIDE;
        const Span qg = piece(rows*two), k = piece(rows*one), v = piece(rows*one), index = piece(rows*HEAD), q = piece(rows*QUERIES*WIDE), out = piece(rows*QUERIES*WIDE);
        product(e, "attention.q", l["attn_q"], p.input, WIDTH, qg, two, rows);
        product(e, "attention.k", l["attn_k"], p.input, WIDTH, k, one, rows);
        product(e, "attention.v", l["attn_v"], p.input, WIDTH, v, one, rows);
        product(e, "attention.index", l["indexer.k_proj"], p.input, WIDTH, index, HEAD, rows);
        e.wait();
        e.step("attention.query", "plain_attention_query", {qg, l["attn_q_norm"].data, q}, groups(QUERIES, rows), LANES);
        e.step("attention.store", "plain_attention_store", {k, v, index, l["attn_k_norm"].data, l.keep.k, l.keep.v, l.keep.index}, groups(SHARED, rows), LANES);
        e.wait();
        e.step("attention.join", "plain_attention", {q, l.keep.k, l.keep.v, qg, out}, groups(QUERIES, rows), LANES);
        e.wait();
        product(e, "attention.output", l["attn_output"], out, QUERIES*WIDE, p.owed, WIDTH, rows);
    }, 1e-4, 2048});

Register r_experts({"experts", "experts.plain", false, 1, ROWS, false, {}, {"plain_product_F32", "plain_product_Q8_0", "plain_expert_choice", "plain_expert_up", "plain_expert_shared", "plain_expert_down"},
    [](const Chip &, const Layer & l) { return l["ffn_gate_exps"].type == "IQ4_XS" && l["ffn_up_exps"].type == "IQ4_XS" && l["ffn_down_exps"].type == "Q4_K" && l["ffn_down_shexp"].type == "Q8_0"; },
    [](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const Span router = piece(rows*EXPERTS), chosen = piece(rows*CHOSEN), share = piece(rows*CHOSEN), up = piece(rows*CHOSEN*INNER), g = piece(rows*INNER), u = piece(rows*INNER), both = piece(rows*INNER), gate = piece(rows);
        product(e, "experts.router", l["ffn_gate_inp"], p.input, WIDTH, router, EXPERTS, rows);
        product(e, "experts.shared", l["ffn_gate_shexp"], p.input, WIDTH, g, INNER, rows);
        product(e, "experts.shared", l["ffn_up_shexp"], p.input, WIDTH, u, INNER, rows);
        product(e, "experts.shared_gate", l["ffn_gate_inp_shexp"], p.input, WIDTH, gate, 1, rows);
        e.wait();
        e.step("experts.choice", "plain_expert_choice", {router, chosen, share}, groups(rows), LANES);
        e.step("experts.shared_silu", "plain_expert_shared", {g, u, both}, groups(rows), LANES);
        e.wait();
        e.step("experts.up", "plain_expert_up", {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, chosen, p.input, up}, groups(INNER, rows*CHOSEN), LANES);
        e.wait();
        e.step("experts.down", "plain_expert_down", {l["ffn_down_exps"].data, chosen, share, up, l["ffn_down_shexp"].data, both, gate, p.owed}, groups(WIDTH, rows), LANES);
    }, 1e-4});

Register r_last({"last", "last.plain", false, 1, ROWS, false, {}, {"plain_mix_norm", "plain_mix_low", "plain_mix_gate", "plain_product_Q8_0", "plain_product_Q6_K"}, always,
    [](Encoder & e, const Layer & l, const Places & p, int rows) {
        mix(e, p, rows, l["output_hc_norm"], l["output_hc_down"], l["output_hc_up"], false);
        e.wait();
        product(e, "last.output", l["output"], p.input, WIDTH, p.scores, TOKENS, rows);
    }, 1e-4});

}  // namespace
}  // namespace core
