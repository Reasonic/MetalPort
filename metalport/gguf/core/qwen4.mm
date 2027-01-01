// Qwen4 on the engine: its plain ways, what a chat keeps, and the list of parts.
#include "qwen4.h"
#include "model.h"
#include "plain.h"
#include <cstring>

namespace qwen4 {
using namespace core;
using core::Chat;
namespace {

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

Register r_mix({"qwen4.mix", "qwen4.mix.plain", false, 1, ROWS, false, {}, {"plain_mix_norm", "plain_product_Q8_0", "plain_mix_low", "plain_product_Q6_K", "plain_mix_gate"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
        mix(e, p, rows, l[(n + "norm").c_str()], l[(n + "down_inject").c_str()], l[(n + "up").c_str()], true);
    }), 1e-4});

Register r_delta({"qwen4.delta", "qwen4.delta.plain", false, 1, ROWS, false, {}, {"plain_product_Q5_K", "plain_product_Q8_0", "plain_delta_window", "plain_delta_heads", "plain_delta_gates", "plain_delta_state", "plain_delta_gate",
    "plain_delta_front"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const int all = CHANNELS + VALUES*HEAD, now = p.guests[0].turn, old = 1 - now;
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
    }), 1e-4});

// Without choosing blocks, so up to 2,048 tokens. The index keys are stored, but not their means.
Register r_attention({"qwen4.attention", "qwen4.attention.plain", false, 1, ROWS, false, {}, {"plain_product_Q8_0", "plain_product_BF16", "plain_attention_query", "plain_attention_store", "plain_attention"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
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
    }), 1e-4, 2048});

Register r_experts({"qwen4.experts", "qwen4.experts.plain", false, 1, ROWS, false, {}, {"plain_product_F32", "plain_product_Q8_0", "plain_expert_choice", "plain_expert_up", "plain_expert_shared", "plain_expert_down"},
    [](const Chip &, const core::Layer & l) { return l["ffn_gate_exps"].type == "IQ4_XS" && l["ffn_up_exps"].type == "IQ4_XS" && l["ffn_down_exps"].type == "Q4_K" && l["ffn_down_shexp"].type == "Q8_0"; },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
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
    }), 1e-4});

Register r_last({"qwen4.last", "qwen4.last.plain", false, 1, ROWS, false, {}, {"plain_mix_norm", "plain_mix_low", "plain_mix_gate", "plain_product_Q8_0", "plain_product_Q6_K"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        mix(e, p, rows, l["output_hc_norm"], l["output_hc_down"], l["output_hc_up"], false);
        e.wait();
        product(e, "last.output", l["output"], p.input, WIDTH, p.scores, TOKENS, rows);
    }), 1e-4});

// One chat for now, so its states lie in the layers.
struct Exp : Model {
    std::vector<Layer> layers;
    Layer end;
    std::vector<const Choice *> mixes, blocks, experts;
    const Choice * last;
    Places first;                           // where a check starts. The swaps of a check are made on a copy
    bool taken = false;

    Exp(Engine & engine, const std::string & path, int room, bool exact) : Model(engine, path, room, exact) {
        expect("qwen4exp.", {{"embedding_length", WIDTH}, {"hyper_connection.count", STREAMS}, {"hyper_connection.low_rank", LOW}, {"ssm.state_size", HEAD}, {"ssm.group_count", KEYS}, {"ssm.time_step_rank", VALUES},
            {"ssm.conv_kernel", WINDOW + 1}, {"attention.head_count", QUERIES}, {"attention.head_count_kv", SHARED}, {"attention.key_length", WIDE}, {"expert_count", EXPERTS}, {"expert_used_count", CHOSEN},
            {"expert_feed_forward_length", INNER}});
        layers.resize(size_t(file.numbers["qwen4exp.block_count"] - file.numbers["qwen4exp.nextn_predict_layers"]));
        need(!layers.empty(), "no layers");
        std::vector<core::Layer *> all;
        for (auto & l : layers) all.push_back(&l);
        fill(all, end, "output");
        constexpr size_t F = 4, STATE = VALUES*HEAD*HEAD*F, WINDOWS = (WINDOW + ROWS)*CHANNELS*F, K = ROWS*KEYS*HEAD*F, V = ROWS*VALUES*HEAD*F, G = 2*ROWS*VALUES*F;
        for (auto & l : layers) {
            l.attention = l.weights.count("attn_q");
            need(!l.weights.count("ple_key"), "the n-gram embeddings are not built yet: use a small test file");
            mixes.push_back(choose("qwen4.mix", l));
            blocks.push_back(choose(l.attention ? "qwen4.attention" : "qwen4.delta", l));
            experts.push_back(choose("qwen4.experts", l));
            load(l);
            if (l.attention) {
                const size_t each = size_t(this->room)*SHARED*WIDE*2, index = size_t(this->room)*HEAD*2;
                plan({{&l.keep.k, each}, {&l.keep.v, each}, {&l.keep.index, index}, {&l.keep.blocks, index}});
            } else for (int t = 0; t < 2; ++t) plan({{&l.keep.state[t], STATE}, {&l.keep.window[t], WINDOWS}, {&l.keep.keys[t], K}, {&l.keep.values[t], V}, {&l.keep.gates[t], G}});
        }
        last = choose("qwen4.last", end);
        load(end);
        plan({{&first.streams, ROWS*STREAMS*WIDTH*F}, {&first.added, ROWS*STREAMS*WIDTH*F}, {&first.owed, ROWS*WIDTH*F}, {&first.amount, ROWS*STREAMS*F}, {&first.next, ROWS*STREAMS*F},
            {&first.input, ROWS*WIDTH*F}, {&first.input16, ROWS*WIDTH*F/2}, {&first.scores, size_t(ROWS)*TOKENS*F}, {&first.scratch, core::Places::SCRATCH}});
    }
    struct Talk : Chat {
        Exp & model;
        Talk(Exp & model) : Chat(model.room), model(model) { need(!model.taken, "Qwen4 has room for one chat only"); model.taken = true; forget(); }
        ~Talk() override { model.taken = false; }
        void forget() override {
            Chat::forget();
            for (auto & l : model.layers) if (!l.attention) for (const auto & s : l.keep.state) memset(s.buffer.contents, 0, s.buffer.length);
        }
    };
    std::unique_ptr<Chat> chat(bool own) override { need(own, "Qwen4's chats have their own memory"); return std::make_unique<Talk>(*this); }
    int vocabulary() const override { return TOKENS; }
    Span score_place() const override { return first.scores; }

    void encode(Pass & pass, const std::vector<Part> & parts, const core::Places & guests) override {
        need(parts.size() == 1, "Qwen4 checks one chat at a time");
        Places p = first;
        std::copy(guests.guests, guests.guests + CHATS, p.guests);
        p.lines = guests.lines;
        const int rows = pass.rows;
        for (int r = 0; r < rows; ++r) file.row(file.tensors.at("token_embd.weight"), parts[0].tokens[r], values(p.owed) + r*WIDTH);
        memset(values(p.streams), 0, size_t(rows)*STREAMS*WIDTH*4);
        memset(values(p.amount), 0, ROWS*STREAMS*4);
        for (size_t i = 0; i < layers.size(); ++i) for (int half = 0; half < 2; ++half) {
            const auto & l = layers[i];
            const Choice * block = half ? experts[i] : blocks[i];
            p.second = half;
            p.input16.buffer = block->at[rows] && block->at[rows]->input16 ? first.input16.buffer : nil;
            pass.part(mixes[i], l, p);
            std::swap(p.streams, p.added);
            std::swap(p.amount, p.next);
            pass.part(block, l, p);
        }
        p.input16.buffer = nil;
        pass.part(last, end, p);
    }
};
Known known({"qwen4exp", [](Engine & e, const std::string & path, int room, bool exact) { return std::make_unique<Exp>(e, path, room, exact); }});

}  // namespace
}  // namespace qwen4
