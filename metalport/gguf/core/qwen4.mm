// Qwen4 on the engine: its plain ways, what a chat keeps, and the list of parts.
#include "qwen4.h"
#include "model.h"
#include "plain.h"
#include "round.h"
#include "qwen4/grams.h"
#include "qwen4/neural.h"
#include <chrono>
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

constexpr size_t F = 4;

Register r_embed({"qwen4.embed", "qwen4.embed.plain", false, 1, WIDEST, false, {}, {"plain_embed_Q5_K", "plain_embed_Q4_K"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        const auto & w = l["token_embd"];
        e.step("embed", ("plain_embed_" + w.type).c_str(), {w.data, p.lines, p.owed, p.streams, p.amount}, groups(rows), LANES);
    }), 1e-4, 1 << 30, WIDEST});

}   // it is asked for by delta.mm too
void plain_delta(Encoder & e, const Layer & l, const Places & p, int rows) {
    Pieces piece{p.scratch};
    constexpr int ALL = CHANNELS + VALUES*HEAD;
    const Span qkvz = piece(rows*ALL), ba = piece(rows*2*VALUES), q = piece(rows*KEYS*HEAD), out = piece(rows*VALUES*HEAD), gated = piece(rows*VALUES*HEAD);
    product(e, "delta.input", l["attn_qkv_gate"], p.input, WIDTH, qkvz, ALL, rows);
    product(e, "delta.ba", l["ssm_beta_alpha"], p.input, WIDTH, ba, 2*VALUES, rows);
    e.wait();
    each(e, p, [&](const Keep & k, const Guest & g, Span) {
        const size_t row = size_t(g.row)*F;
        e.step("delta.window", "plain_delta_window", {qkvz + row*ALL, k.window[1 - g.turn], k.window[g.turn]}, groups(CHANNELS/256, WINDOW + g.rows), LANES);
        e.step("delta.gates", "plain_delta_gates", {ba + row*2*VALUES, l["ssm_dt"].data, l["ssm_a"].data, k.gates[g.turn]}, groups(g.rows), LANES, uint32_t(ROWS));
    });
    e.wait();
    each(e, p, [&](const Keep & k, const Guest & g, Span lines) {
        e.step("delta.heads", "plain_delta_heads", {k.window[g.turn], l["ssm_conv1d"].data, lines, q + size_t(g.row)*KEYS*HEAD*F, k.keys[g.turn], k.values[g.turn]}, groups(CHANNELS/HEAD, g.rows), LANES);
    });
    e.wait();
    each(e, p, [&](const Keep & k, const Guest & g, Span lines) {
        const int now = g.turn, old = 1 - now;
        e.step("delta.state", "plain_delta_state", {k.state[old], k.keys[old], k.values[old], k.gates[old], q + size_t(g.row)*KEYS*HEAD*F, k.keys[now], k.values[now], k.gates[now], k.state[now],
            out + size_t(g.row)*VALUES*HEAD*F, lines}, groups(VALUES), MTLSizeMake(HEAD, 1, 1), uint32_t(ROWS));
        e.step("delta.front", "plain_delta_front", {k.window[now]}, groups(CHANNELS/256), LANES);
    });
    e.wait();
    e.step("delta.gate", "plain_delta_gate", {out, l["ssm_norm"].data, qkvz, gated}, groups(VALUES, rows), LANES);
    e.wait();
    product(e, "delta.output", l["ssm_out"], gated, VALUES*HEAD, p.owed, WIDTH, rows);
}
namespace {
Register r_delta({"qwen4.delta", "qwen4.delta.plain", false, 1, ROWS, false, {}, {"plain_product_Q5_K", "plain_product_Q8_0", "plain_delta_window", "plain_delta_heads", "plain_delta_gates", "plain_delta_state", "plain_delta_gate",
    "plain_delta_front"}, always,
    steps(plain_delta), 1e-4});

// The choice compares each group with each other one, so a long chat is slow
Register r_attention({"qwen4.attention", "qwen4.attention.plain", false, 1, ROWS, false, {}, {"plain_product_Q8_0", "plain_product_BF16", "plain_attention_query", "plain_attention_store", "plain_attention_groups", "plain_attention_own",
    "plain_attention_scores", "plain_attention_choice", "plain_attention"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        constexpr int TWO = QUERIES*2*WIDE, ONE = SHARED*WIDE, FEW = SCOUTS*HEAD;
        const Span qg = piece(rows*TWO), k = piece(rows*ONE), v = piece(rows*ONE), index = piece(rows*HEAD), scout = piece(rows*FEW), q = piece(rows*QUERIES*WIDE), turned = piece(rows*FEW), own = piece(rows*HEAD), out = piece(rows*QUERIES*WIDE);
        int most = 0;
        for (int i = 0; i < p.chats; ++i) most = std::max(most, p.guests[i].tokens/FOUR);
        most = (most + 31)/32*32;
        const Span scores = piece(int64_t(rows)*most), taken = piece((int64_t(rows)*most + 3)/4);
        need(taken.at + size_t(rows)*size_t(most) <= p.scratch.at + core::Places::SCRATCH, "the plain attention has no room for so many tokens");
        product(e, "attention.q", l["attn_q"], p.input, WIDTH, qg, TWO, rows);
        product(e, "attention.k", l["attn_k"], p.input, WIDTH, k, ONE, rows);
        product(e, "attention.v", l["attn_v"], p.input, WIDTH, v, ONE, rows);
        product(e, "attention.index", l["indexer.k_proj"], p.input, WIDTH, index, HEAD, rows);
        product(e, "attention.scout", l["indexer.q_proj"], p.input, WIDTH, scout, FEW, rows);
        e.wait();
        struct Head { uint32_t heads, size, step; };
        struct Lots { uint32_t at, groups; } lots[CHATS];
        const auto at = [&](const Guest & g, Span s, int width) { return s + size_t(g.row)*size_t(width)*F; };
        const auto number = [&](const Keep & k) { return &k - p.keep; };
        each(e, p, [&](const Keep & keep, const Guest & g, Span lines) {
            lots[number(keep)] = {keep.at, g.tokens/FOUR > TOP ? uint32_t(most) : 0};
            e.step("attention.query", "plain_attention_query", {at(g, qg, TWO), l["attn_q_norm"].data, lines, at(g, q, QUERIES*WIDE)}, groups(QUERIES, g.rows), LANES, Head{QUERIES, WIDE, 2*WIDE});
            e.step("attention.query", "plain_attention_query", {at(g, scout, FEW), l["indexer.q_norm"].data, lines, at(g, turned, FEW)}, groups(SCOUTS, g.rows), LANES, Head{SCOUTS, HEAD, HEAD});
            e.step("attention.store", "plain_attention_store", {at(g, k, ONE), at(g, v, ONE), at(g, index, HEAD), l["attn_k_norm"].data, lines, keep.table}, groups(SHARED, g.rows), LANES, keep.at);
        });
        e.wait();
        each(e, p, [&](const Keep & keep, const Guest & g, Span lines) {
            e.step("attention.groups", "plain_attention_groups", {l["indexer.k_norm"].data, keep.table}, groups((ROWS + g.rows)/FOUR + 2), LANES, keep.at);
            e.step("attention.own", "plain_attention_own", {l["indexer.k_norm"].data, keep.table, lines, at(g, own, HEAD)}, groups(g.rows), LANES, keep.at);
        });
        e.wait();
        for (int step = 0; step < 2; ++step) {
            each(e, p, [&](const Keep & keep, const Guest & g, Span lines) {
                const Lots & lot = lots[number(keep)];
                if (!lot.groups) return;
                if (!step) e.step("attention.scores", "plain_attention_scores", {at(g, turned, FEW), keep.table, lines, at(g, own, HEAD), at(g, scores, most)}, groups(most/32, g.rows), LANES, lot);
                else e.step("attention.choice", "plain_attention_choice", {at(g, scores, most), taken + size_t(g.row)*size_t(most)}, groups(most/32, g.rows), LANES, lot);
            });
            e.wait();
        }
        each(e, p, [&](const Keep & keep, const Guest & g, Span lines) {
            e.step("attention.look", "plain_attention", {at(g, q, QUERIES*WIDE), keep.table, at(g, qg, TWO), lines, taken + size_t(g.row)*size_t(most), at(g, out, QUERIES*WIDE)}, groups(QUERIES, g.rows), LANES, lots[number(keep)]);
        });
        e.wait();
        product(e, "attention.output", l["attn_output"], out, QUERIES*WIDE, p.owed, WIDTH, rows);
    }), 1e-4});

Register r_ngram({"qwen4.ngram", "qwen4.ngram.plain", false, 1, ROWS, false, {}, {"plain_product_BF16", "plain_gram_gate", "plain_gram_window", "plain_gram_conv", "plain_gram_front"},
    [](const Chip &, const core::Layer & l) { return l["ple_key"].type == "BF16" && l["ple_value"].type == "BF16" && l["ple_conv1d"].type == "F16"; },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        constexpr int ALL = STREAMS*WIDTH;
        const Span key = piece(rows*ALL), value = piece(rows*WIDTH);
        product(e, "ngram.key", l["ple_key"], p.grams, WIDTH, key, ALL, rows);
        product(e, "ngram.value", l["ple_value"], p.grams, WIDTH, value, WIDTH, rows);
        e.wait();
        each(e, p, [&](const Keep & k, const Guest & g, Span) {
            const size_t row = size_t(g.row)*F;
            e.step("ngram.gate", "plain_gram_gate", {p.streams + row*ALL, p.owed + row*WIDTH, p.amount + row*STREAMS, key + row*ALL, value + row*WIDTH, l["ple_norm_key"].data, l["ple_norm_query"].data, l["ple_norm_conv"].data,
                p.added + row*ALL, k.grams[g.turn]}, groups(STREAMS, g.rows), LANES);
            e.step("ngram.window", "plain_gram_window", {k.grams[1 - g.turn], k.grams[g.turn]}, groups(ALL/256, GRAMS), LANES);
        });
        e.wait();
        each(e, p, [&](const Keep & k, const Guest & g, Span lines) {
            const size_t row = size_t(g.row)*F;
            e.step("ngram.conv", "plain_gram_conv", {k.grams[g.turn], l["ple_conv1d"].data, lines, p.added + row*ALL, p.owed + row*WIDTH}, groups(ALL/256, g.rows), LANES);
        });
        e.wait();
        each(e, p, [&](const Keep & k, const Guest & g, Span) { e.step("ngram.front", "plain_gram_front", {k.grams[g.turn]}, groups(ALL/256), LANES); });
    }), 1e-4});

Register r_experts({"qwen4.experts", "qwen4.experts.plain", false, 1, ROWS, false, {}, {"plain_product_F32", "plain_product_Q8_0", "plain_expert_choice", "plain_expert_up", "plain_expert_shared", "plain_expert_down"},
    [](const Chip &, const core::Layer & l) { return l["ffn_gate_exps"].type == "IQ4_XS" && l["ffn_up_exps"].type == "IQ4_XS" && l["ffn_down_exps"].type == "Q4_K" && l["ffn_down_shexp"].type == "Q8_0"; },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const Span router = piece(rows*EXPERTS), chosen = p.chosen, share = piece(rows*CHOSEN), up = piece(rows*CHOSEN*INNER), g = piece(rows*INNER), u = piece(rows*INNER), both = piece(rows*INNER), gate = piece(rows);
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

Register r_last({"qwen4.last", "qwen4.last.plain", false, 1, ROWS, false, {}, {"plain_mix_norm", "plain_mix_low", "plain_mix_gate", "plain_product_Q8_0"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) { mix(e, p, rows, l["output_hc_norm"], l["output_hc_down"], l["output_hc_up"], false); }), 1e-4});

Register r_table({"qwen4.table", "qwen4.table.plain", false, 1, ROWS, false, {}, {"plain_product_Q6_K"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        e.step("table", "plain_product_Q6_K", {l["output"].data, p.input, p.scores}, groups(p.words, rows), LANES, Product{WIDTH, WIDTH, TOKENS});
    }), 1e-4});

struct Exp;
struct Talk : Chat {
    std::vector<Keep> keep;                 // by layer. Not the addresses in `tables`: they can be lent
    Span states;                            // of all layers: place 0, and place 1 behind it. Its own memory or lent
    Span moves[2];                          // for round_settle_rows: what the check with this turn keeps row by row
    int entries = 0;
    size_t half;                            // bytes of a place
    std::vector<std::pair<size_t, size_t>> order;       // for memory(), layer by layer with place 0 and 1, as in the files that tests have written: where each piece begins, and its bytes
    std::vector<int32_t> text;              // its tokens, for the n-gram layer
    Talk(Exp & model, bool own);
    void lie(const Exp & model, Span at);   // its states are there
    void forget() override;
    std::vector<std::pair<char *, size_t>> memory() const override;
};

struct Exp : Model {
    std::vector<Layer> layers;
    Layer start, end;
    std::vector<const Choice *> mixes, blocks, experts;
    const Choice * embed, * last, * table, * ngram = nullptr;
    Places first;                           // where a check starts. The swaps of a check are made on a copy
    std::unique_ptr<Grams> grams;
    std::map<int, Span> taken;              // layers whose first mixed input the draft reads, and its places for it [ROWS][WIDTH]
    int whole = 0;                          // layers with attention
    int grams_at = 0;                       // the layer with n-gram embeddings
    std::unique_ptr<Neural> neural;         // for long prompts, see read_together. Null: this Mac can't do it
    Places second;                          // where the second of two pieces has its values. Made for the first long prompt
    std::map<int, Span> second_taken;       // the same for the draft's
    Span products;                          // the input product of a delta net from the Neural Engine, at the end of the scratch memory: of the ways for long pieces none gets that far
    std::unique_ptr<Lane> reader;           // brings the n-gram rows of the pieces

    Exp(Engine & engine, const std::string & path, int room, bool exact) : Model(engine, path, room, exact) {
        expect("qwen4exp.", {{"embedding_length", WIDTH}, {"hyper_connection.count", STREAMS}, {"hyper_connection.low_rank", LOW}, {"ssm.state_size", HEAD}, {"ssm.group_count", KEYS}, {"ssm.time_step_rank", VALUES},
            {"ssm.conv_kernel", WINDOW + 1}, {"attention.head_count", QUERIES}, {"attention.head_count_kv", SHARED}, {"attention.key_length", WIDE}, {"attention.layer_norm_rms_epsilon", EPS}, {"rope.freq_base", ROPE},
            {"rope.dimension_count", 64}, {"attention.indexer.head_count", SCOUTS}, {"attention.indexer.key_length", HEAD}, {"attention.indexer.top_k", TOP*FOUR}, {"expert_count", EXPERTS}, {"expert_used_count", CHOSEN},
            {"expert_feed_forward_length", INNER}});
        layers.resize(size_t(file.numbers["qwen4exp.block_count"] - file.numbers["qwen4exp.nextn_predict_layers"]));
        need(!layers.empty() && layers.size() <= LAYERS, "number of layers");
        std::vector<core::Layer *> all;
        for (auto & l : layers) all.push_back(&l);
        fill({}, start, "token_embd");
        fill(all, end, "output");
        no_more({"token_embd.", "output", "per_layer_token_embd."}, int(file.numbers["qwen4exp.block_count"]));
        std::vector<double> states, ratios, hashed;            // which layers are of which kind: the weights say it, and the keys have to agree
        for (const auto & l : layers) {
            const bool a = l.weights.count("attn_q");
            states.push_back(!a); ratios.push_back(a ? FOUR : 0);
            if (l.weights.count("ple_key")) hashed.push_back(l.number);
        }
        expect("qwen4exp.", "attention.recurrent_layers", states);
        expect("qwen4exp.", "attention.compress_ratios", ratios);
        expect("qwen4exp.", "ple.layers", hashed);
        constexpr int LANE = STREAMS*WIDTH, DOWN = LOW + STREAMS;
        agree({&start}, {{"token_embd", {WIDTH, TOKENS}, "Q5_K"}});
        agree({&end}, {{"output", {WIDTH, TOKENS}, "Q6_K"}, {"output_hc_down", {LANE, LOW}, "Q8_0"}, {"output_hc_norm", {LANE}, "F32"}, {"output_hc_up", {LOW, LANE}, "Q8_0"}});
        agree(all, {{"ffn_gate_inp", {WIDTH, EXPERTS}, "F32"}, {"ffn_gate_inp_shexp", {WIDTH}, "F32"}, {"ffn_gate_exps", {WIDTH, INNER, EXPERTS}, "IQ4_XS"}, {"ffn_up_exps", {WIDTH, INNER, EXPERTS}, "IQ4_XS"},
            {"ffn_down_exps", {INNER, WIDTH, EXPERTS}, "Q4_K"}, {"ffn_gate_shexp", {WIDTH, INNER}, "Q8_0"}, {"ffn_up_shexp", {WIDTH, INNER}, "Q8_0"}, {"ffn_down_shexp", {INNER, WIDTH}, "Q8_0"},
            {"hc_attn_down_inject", {LANE, DOWN}, "Q8_0"}, {"hc_attn_norm", {LANE}, "F32"}, {"hc_attn_up", {LOW, LANE}, "Q6_K"}, {"hc_ffn_down_inject", {LANE, DOWN}, "Q8_0"}, {"hc_ffn_norm", {LANE}, "F32"}, {"hc_ffn_up", {LOW, LANE}, "Q6_K"},
            {"ssm_a", {VALUES}, "F32", 1}, {"ssm_beta_alpha", {WIDTH, 2*VALUES}, "Q8_0", 1}, {"ssm_conv1d", {WINDOW + 1, CHANNELS}, "F32", 1}, {"ssm_dt", {VALUES}, "F32", 1}, {"ssm_norm", {HEAD}, "F32", 1},
            {"attn_qkv_gate", {WIDTH, CHANNELS + VALUES*HEAD}, "Q5_K", 1}, {"ssm_out", {VALUES*HEAD, WIDTH}, "Q8_0", 1},
            {"attn_q", {WIDTH, 2*QUERIES*WIDE}, "Q8_0", 2}, {"attn_k", {WIDTH, SHARED*WIDE}, "Q8_0", 2}, {"attn_v", {WIDTH, SHARED*WIDE}, "Q8_0", 2}, {"attn_output", {QUERIES*WIDE, WIDTH}, "Q8_0", 2},
            {"attn_q_norm", {WIDE}, "F32", 2}, {"attn_k_norm", {WIDE}, "F32", 2}, {"indexer.q_proj", {WIDTH, SCOUTS*HEAD}, "BF16", 2}, {"indexer.k_proj", {WIDTH, HEAD}, "BF16", 2}, {"indexer.q_norm", {HEAD}, "F32", 2}, {"indexer.k_norm", {HEAD}, "F32", 2},
            {"ple_conv1d", {4, LANE}, "F16", 3}, {"ple_key", {WIDTH, LANE}, "BF16", 3}, {"ple_norm_conv", {LANE}, "F32", 3}, {"ple_norm_key", {LANE}, "F32", 3}, {"ple_norm_query", {LANE}, "F32", 3}, {"ple_value", {WIDTH, WIDTH}, "BF16", 3}});
        // Before anything is loaded: its table may be missing or another one
        if (std::any_of(layers.begin(), layers.end(), [](const auto & l) { return l.weights.count("ple_key"); })) grams = std::make_unique<Grams>(file);
        // Besides the weights: about 1.3 GB for the places of long pieces, the Neural Engine's part and the cache of the n-gram table, which itself stays on the disk (1.2 measured on an M4 Max without a draft),
        // and 0.7 GB of kept chats, the most that its worker keeps
        constexpr size_t BESIDE = 2'000'000'000;
        engine.enough(filled + BESIDE);
        // All is chosen before anything is loaded, so that the kernels can be made meanwhile: else the first prompt waits for them
        embed = choose("qwen4.embed", start);
        for (auto & l : layers) {
            l.attention = l.weights.count("attn_q");
            l.grams = l.weights.count("ple_key");
            whole += l.attention;
            if (l.grams) { grams_at = int(&l - layers.data()); need(!ngram, "n-gram embeddings in two layers"); ngram = choose("qwen4.ngram", l); }
            mixes.push_back(choose("qwen4.mix", l));
            blocks.push_back(choose(l.attention ? "qwen4.attention" : "qwen4.delta", l));
            experts.push_back(choose("qwen4.experts", l));
            raw.clear();                        // what an order has looked at would be taken for the next layer's
        }
        shelves = {{size_t(whole)*SHARE/BLOCK, 0}};
        last = choose("qwen4.last", end);
        table = choose("qwen4.table", end);
        raw.clear();
        settle({last, table});
        const size_t n = size_t(most);
        plan({{&first.streams, n*STREAMS*WIDTH*F}, {&first.added, n*STREAMS*WIDTH*F}, {&first.owed, n*WIDTH*F}, {&first.amount, n*STREAMS*F}, {&first.next, n*STREAMS*F},
            {&first.input, n*WIDTH*F}, {&first.input16, n*WIDTH*F/2}, {&first.grams, n*WIDTH*F}, {&first.scores, size_t(ROWS)*TOKENS*F}, {&first.chosen, n*CHOSEN*F}, {&first.scratch, core::Places::SCRATCH*size_t(most > ROWS ? std::max(4, most/128) : 1)}});
        walk();
        load(start);
        for (auto & l : layers) load(l);
        load(end);
        // Only ways for long pieces know products of somebody else, and only from the M4 on the Neural Engine is fast enough
        if (const char * v = getenv("CORE_TWO")) { trial.gpu = true; together = atoi(v); }          // for tests, from so many tokens on: two pieces in turns as below, but all on the GPU, which has to give the same bits
        // As long as it's off by default, only CORE_LONG asks for it: otherwise every start would load the models for nothing
        if (getenv("CORE_LONG") && !exact && !engine.models.empty() && can_together() && cores_ready()) {
            std::vector<const Tensor *> weights;
            bool all = true;
            for (const auto & l : layers) {
                const Tensor * w = &l[l.attention ? "attn_q" : "attn_qkv_gate"];
                const bool fits = Neural::fits(engine.chip, *w);
                all = all && (fits || l.attention);             // the delta nets are what it's for, q is a little more
                weights.push_back(fits ? w : nullptr);
            }
            if (all) { neural = std::make_unique<Neural>(engine, std::move(weights)); neural->prepare(); }
        }
    }
    std::unique_ptr<Chat> chat(bool own) override { return std::make_unique<Talk>(*this, own); }
    bool neural_helps() const override { return engine.chip.matrices && !engine.chip.unit && can_together() && cores_ready(); }        // the chip's part of Neural::fits
    int vocabulary() const override { return TOKENS; }
    Span score_place() const override { return first.scores; }
    void hold(const std::vector<Part> & parts, std::vector<id<MTLResource>> & list) override {
        for (const auto & p : parts) { list.insert(list.end(), p.chat->held.begin(), p.chat->held.end()); if (auto * s = static_cast<Talk *>(p.chat)->states.buffer) list.push_back(s); }
    }

    // A check, or a piece of a prompt, on its way through the layers: enter, then mix and block in turns until all layers are through, then leave. In between another piece may have its turn
    struct Walk {
        Pass & pass;
        const std::vector<Part> & parts;
        const Places & at;                      // where its values begin
        const std::map<int, Span> & taken;      // see Exp::taken
        Places p = at;                          // where they are by now: mixes swap the places
        Keep keep[CHATS] = {};
        size_t layer = 0;
        int half = 0;                           // 0: delta or attention comes next, 1: the experts
        bool later = false;                     // the n-gram rows come while the chip works
        bool few = false;                       // the places begin at the wanted rows by now
        size_t skipped() const { return size_t(pass.rows - pass.wanted)*F; }
        Walk(Pass & pass, const std::vector<Part> & parts, const Places & at, const std::map<int, Span> & taken) : pass(pass), parts(parts), at(at), taken(taken) {}
        Walk(const Walk &) = delete;            // `p` has the address of `keep`
        // Of a piece of a prompt only the last rows give scores. So behind the keys, values and states of the last layer only these go on. A test that looks at every part sees all rows
        void skip() {
            few = true;
            const size_t n = skipped();
            p.streams = p.streams + n*STREAMS*WIDTH; p.added = p.added + n*STREAMS*WIDTH; p.owed = p.owed + n*WIDTH; p.amount = p.amount + n*STREAMS; p.next = p.next + n*STREAMS;
            p.chosen = p.chosen + n*CHOSEN; p.lines = p.lines + n/F*sizeof(Line);
            p.guests[0].rows = pass.wanted;
        }
    };
    void enter(Walk & w, const core::Places & guests) {
        auto & [pass, parts, at, all, p, keep, layer, half, later, few] = w;
        std::copy(guests.guests, guests.guests + CHATS, p.guests);
        p.chats = guests.chats; p.lines = guests.lines; p.keep = keep;
        const auto began = std::chrono::steady_clock::now();
        // For a long piece the processor fetches them while the chip has layer 0
        later = ngram && pass.rows > ROWS && parts[0].tokens && pass.buffer && !watch;
        if (later) {
            auto * talk = static_cast<Talk *>(parts[0].chat);
            const size_t old = size_t(talk->stored), n = size_t(parts[0].count);
            this->text(*talk, int(old), parts[0].tokens, int(n));
            pass.later = [this, talk, old, n, to = values(at.grams)] { need(!fault("rows"), "the n-gram rows can't be read: a test wants it"); grams->rows(talk->text.data(), old, n, to); };
        } else if (ngram) for (size_t c = 0; c < parts.size(); ++c) if (parts[c].tokens) {
            auto & text = static_cast<Talk *>(parts[c].chat)->text;
            const size_t old = size_t(parts[c].chat->stored), n = size_t(parts[c].count);
            this->text(*parts[c].chat, int(old), parts[c].tokens, int(n));
            float * to = values(p.grams) + size_t(p.guests[c].row)*WIDTH;
            const int * parents = parts[c].parents;
            if (!parents) { grams->rows(text.data(), old, n, to); continue; }
            // in a tree a row's older tokens are those on its path
            const auto older = [&](int row, int back) { for (; back && row; --back) row = parents[row]; const int64_t at = int64_t(old) + row - back; return at < 0 ? int64_t(-1) : int64_t(text[size_t(at)]); };
            for (int r = 0; r < int(n); ++r) grams->row(text[old + size_t(r)], older(r, 1), older(r, 2), to + size_t(r)*WIDTH);
        }
        times.fetched = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        pass.beside = [this, &w](Encoder & e) {                         // the two stretches of a layer: keys and values. The keys for choosing groups, and the groups, are only read where they are complete
            const Blank how = {uint32_t(BLOCK), uint32_t(VALUES_AT/BLOCK), uint32_t(SHARE), uint32_t(FOUR), uint32_t(w.pass.rows > ROWS ? BLANK_ALL : BLANK_BEHIND), 0};
            for (size_t c = 0; c < w.parts.size(); ++c) { e.chat(int(c)); blank(e, w.parts[c].chat->tables[0], whole, 2, how); }
        };
        pass.part(embed, start, p);
    }
    // In front of a block: n-gram embeddings where a layer has them, then the mix. False: the piece is over, as no later token sees what would follow
    bool mix(Walk & w) {
        auto & [pass, parts, at, all, p, keep, i, half, later, few] = w;
        const auto & l = layers[i];
        const int rows = pass.rows;
        if (!half) for (size_t c = 0; c < parts.size(); ++c) { const auto & t = *static_cast<Talk *>(parts[c].chat); keep[c] = t.keep[i]; if (l.attention) keep[c].table = t.tables[0]; }
        if (!half && l.grams) {
            if (pass.e.pause) pass.e.pause(pass.e);
            if (later) pass.halt();
            pass.part(ngram, l, p);
            std::swap(p.streams, p.added);
            if (inside) pass.show("grams", int(i), p.streams, STREAMS*WIDTH);
        }
        const Choice * block = half ? experts[i] : blocks[i];
        const auto wanted = half ? all.end() : all.find(int(i));
        if (half && i + 1 == layers.size() && pass.silent) return false;
        if (half && i + 1 == layers.size() && w.skipped() && !watch) w.skip();
        const int now = few ? pass.wanted : rows;
        const size_t ahead = few ? w.skipped()*WIDTH : 0;
        p.input = (wanted == all.end() ? at.input : wanted->second) + ahead;
        need(wanted == all.end() || p.input.buffer.length >= p.input.at + size_t(rows)*WIDTH*F, "the draft's place for a layer's input is too small for this piece");
        p.second = half;
        // Which formats of its input the block reads. A way for long pieces only reads the one it asks for, the others may read both
        bool halves = false, full = wanted != all.end() || watch || now <= ROWS || sets(block, now);
        for (const int n : sets(block, now) ? sets_of(now) : std::vector<int>{now}) if (const Way * way = block->at[n]) (way->input16 ? halves : full) = true;
        p.input16 = at.input16 + ahead/2;
        if (!halves) p.input16.buffer = nil;
        p.input32 = full;
        pass.part(mixes[i], l, p, few);
        std::swap(p.streams, p.added);
        std::swap(p.amount, p.next);
        if (!half && i && !l.grams) pass.show("l_last", int(i) - 1, p.streams, STREAMS*WIDTH);
        if (inside) { pass.show(half ? "streams_2" : "streams", int(i), p.streams, STREAMS*WIDTH); pass.show(half ? "input_2" : "input", int(i), p.input, WIDTH); }
        return true;
    }
    void block(Walk & w) {
        auto & [pass, parts, at, all, p, keep, i, half, later, few] = w;
        const auto & l = layers[i];
        pass.part(half ? experts[i] : blocks[i], l, p, few);
        if (half) pass.show("experts", int(i), p.chosen, CHOSEN);           // these are int. In front of ffn_out, so that a test knows by then where the choice differs
        pass.show(half ? "ffn_out" : l.attention ? "attn_output" : "linear_attn_out", int(i), p.owed, WIDTH);
        if (half) ++i;
        half ^= 1;
    }
    void leave(Walk & w) {
        auto & [pass, parts, at, all, p, keep, layer, half, later, few] = w;
        if (!few && w.skipped()) w.skip();
        p.input = at.input + w.skipped()*WIDTH;
        p.input16 = at.input16 + w.skipped()*WIDTH/2;
        if (const Way * way = table->at[pass.wanted]; !way || !way->input16) p.input16.buffer = nil;
        p.input32 = true;
        pass.part(last, end, p, true);
        if (pass.wanted == pass.rows) pass.show("result_norm", -1, p.input, WIDTH);
        pass.part(table, end, p, true);
    }
    void encode(Pass & pass, const std::vector<Part> & parts, const core::Places & guests) override {
        Walk w(pass, parts, first, taken);
        enter(w, guests);
        while (w.layer < layers.size()) { if (!mix(w)) return; block(w); }
        leave(w);
    }

    // ---- A long prompt with two pieces under way
    // Where a delta net comes next, a piece stops behind the mix, and the other one has its turn. Meanwhile the Neural Engine calculates the delta net's input product. Each piece goes one turn further at a time, and
    // the older one is always ahead, so in every layer a piece finds what those before it have left. Only the last piece has nobody beside it at its end: then the GPU does these products, too.
    struct Turn {
        std::vector<Part> parts;
        core::Places guests;
        id<MTLBuffer> numbers = nil, behind = nil;
        std::unique_ptr<Pass> pass;
        std::unique_ptr<Walk> walk;
        int first = 0;                          // its first token's place in the prompt
        uint64_t product = 0;                   // what the Neural Engine's count has to reach before it goes on. 0: nothing
        bool begun = false;
        struct Sent { uint64_t number, product; };
        std::vector<Sent> sent;                 // for trial.segments: of each submission its number and the product it waited for
    };
    bool can_together() const override { return !exact && most > ROWS && !engine.trace && !engine.stamps && !watch; }
    int together_from(int) const override { static const int from = getenv("CORE_LONG") ? atoi(getenv("CORE_LONG")) : NEVER; return can_together() && neural && neural->works() ? std::max(ROWS + 1, from) : NEVER; }
    // At most two pieces at once. A chat with states can't go back, so a prompt that is given up ends behind them. It costs next to nothing, as pairs don't overlap anyway. Equal shares, see pieces_of
    int longest_of(int left) const override {
        const bool unit = !trial.gpu && neural && neural->works();
        if (!trial.pieces.empty() || (!unit && !trial.gpu)) return std::min(left, LONGEST);
        const int both = std::min(LONGEST, 2*std::min(trial.widest ? std::min(trial.widest, most) : most, unit ? neural->most() : most)), times = (left + both - 1)/both;
        return times > 1 ? even((left + times - 1)/times) : left;
    }
    // Rows that are neighbours in a piece go through the chip's steps together, and other neighbours round differently. So every cut is at a multiple of 32, as with pieces of 256, 512 and 1,024: then a prompt has the
    // same bits however it is divided. Up, so that the last piece is never the longest
    static int even(int rows) { return (rows + 31)/32*32; }
    // One after the other: whole pieces and the rest, which gets some tokens of the one before it if it would be shorter than what one check can do.
    // Two in turns: an even number of equal pieces, as the Neural Engine only helps a piece that has another one beside it
    static std::vector<int> pieces_of(int n, int widest, bool two) {
        constexpr int LEAST = 128;
        std::vector<int> all;
        if (two) {
            int count = (n + widest - 1)/widest;
            if (count%2 && n/(count + 1) >= LEAST) ++count;
            for (; count > 1; --count) { all.push_back(std::min(even((n + count - 1)/count), widest)); n -= all.back(); }
            all.push_back(n);
            return all;
        }
        for (; n > 0; n -= widest) all.push_back(std::min(n, widest));
        if (all.size() > 1 && all.back() <= ROWS) { all[all.size() - 2] -= 2*ROWS; all.back() += 2*ROWS; }
        return all;
    }
    // Does a piece stop in front of this layer, because the Neural Engine calculates a product of it?
    bool handed(size_t i) const { return !layers[i].attention || (neural && neural->has(int(i)) && !trial.no_q); }
    // The product only helps where these layers take the whole piece at once, and not in sets
    bool whole_deltas(const std::vector<int> & sizes) {
        for (size_t i = 0; i < layers.size(); ++i) if (handed(i)) for (const int n : sizes) if (n > ROWS && !blocks[i]->at[n]) return false;
        return true;
    }
    const float * read_together(Chat & chat, const int32_t * tokens, int n, int scores, const Follow & follow, const Stop &) override {
        need(can_together() && n > ROWS && scores == 1, "this model can't read this prompt with two pieces at once");
        const int room = trial.widest ? std::min(trial.widest, most) : most;
        const auto divided = [&](bool two, int widest) { return trial.pieces.empty() ? pieces_of(n, widest, two) : trial.pieces; };
        bool unit = false;
        std::vector<int> sizes;
        if (!trial.off && !trial.gpu && neural && neural->works()) {
            sizes = divided(true, std::min(room, neural->most()));
            unit = sizes.size() > 1 && *std::max_element(sizes.begin(), sizes.end()) <= neural->most() && whole_deltas(sizes) && neural->begin(sizes);
        }
        struct End { Neural * n; ~End() { if (n) n->end(); } } end_of{unit ? neural.get() : nullptr};
        const bool two = unit || trial.gpu;
        if (unit) neural->wake(); else sizes = divided(two, room);
        int sum = 0;
        for (const int s : sizes) { sum += s; need(s > ROWS && s <= most, "size of a piece"); }
        need(sum == n, "the pieces are not the whole prompt");
        if (two) room_for_two(*std::max_element(sizes.begin(), sizes.end()));
        if (!reader) reader = std::make_unique<Lane>(engine.chip.device);
        if (!brought) brought = [engine.chip.device newSharedEvent];
        static_cast<Talk &>(chat).text.reserve(size_t(chat.stored + n));       // the reader looks at the front while later pieces write behind it

        const int stored = chat.stored, turn = chat.turn;
        id<MTLSharedEvent> chip = [engine.chip.device newSharedEvent];
        uint64_t sent = 0, rows = halts, free[2] = {};         // free: when the chip has read the n-gram rows of the piece before in this place
        std::exception_ptr wrong;
        std::unique_ptr<Turn> under[2];
        std::vector<std::unique_ptr<Turn>> through;
        size_t next = 0;
        int at = 0;
        const auto go = [&](Turn & t, size_t place, bool beside) {
            auto & pass = *t.pass;
            pass.resume(t.product ? neural->lane.count : nil, t.product);
            t.sent.push_back({sent + 1, t.product});
            if (!t.begun) {
                t.begun = true;
                enter(*t.walk, t.guests);
                need(bool(pass.later) == (ngram != nullptr), "n-gram rows of a long piece");
                if (ngram) reader->add(chip, free[place], "rows", [this, &wrong, get = std::move(pass.later), number = ++rows] {
                    try { get(); } catch (...) { wrong = std::current_exception(); }
                    brought.signaledValue = number;             // in any case, as the chip waits for it
                });
                pass.later = nullptr;
                free[place] = 0;
                count(t.parts);
            } else {
                if (t.product) { const Span & to = layers[t.walk->layer].attention ? first.scratch : products; neural->add(pass.e, int(place), to); pass.e.wait(); t.walk->p.products = to; }
                block(*t.walk);
                t.walk->p.products = {};
                t.product = 0;
            }
            auto & w = *t.walk;
            bool over = false;
            while (!(over = w.layer == layers.size())) {
                if (!mix(w)) { over = true; break; }
                if (beside && !w.half && handed(w.layer)) break;
                block(w);
            }
            if (!over) {
                const bool give = unit && w.p.input16.buffer && !neural->failed();          // after a failure the block does it itself
                if (give) neural->open(pass.e, int(place), int(w.layer), w.p.input16, pass.rows);
                pass.pause(chip, ++sent);
                if (give) t.product = neural->start(int(place), chip, sent);
                if (!free[place] && (!grams_at || int(w.layer) >= grams_at)) free[place] = sent;
                return false;
            }
            if (w.layer == layers.size()) leave(w);
            // The draft's steps for the rows of this piece that it wants. They use the scratch memory
            const int from = std::max(t.first, follow.from), behind = t.first + pass.rows - from;
            if (follow.steps && behind > 0) {
                t.behind = [engine.chip.device newBufferWithLength:1024 + size_t(behind)*sizeof(Line) options:MTLResourceStorageModeShared];
                const auto guests = rows_behind(pass.e, t.behind, stored + from, behind);
                std::map<int, Span> streams;
                for (const auto & [layer, s] : w.taken) streams[layer] = s + size_t(from - t.first)*WIDTH*F;
                pass.e.chat(-1);
                follow.steps(pass.e, guests, streams, follow.from);
            }
            pass.pause(chip, ++sent);
            if (!free[place]) free[place] = sent;
            return true;
        };
        try {
            for (size_t place = 0;; place ^= size_t(two)) {
                auto & t = under[place];
                if (!t) {
                    if (next == sizes.size()) { if (!under[place ^ 1]) break; continue; }
                    t = std::make_unique<Turn>();
                    const int some = sizes[next++];
                    t->parts = {{&chat, tokens + at, some, false}};
                    t->first = at; at += some;
                    t->pass = std::make_unique<Pass>(Pass{*this, {}, 0, 0, 0, nil, {}});
                    t->pass->silent = next < sizes.size();
                    t->guests = number(*t->pass, t->numbers, t->parts, 1);
                    t->walk = std::make_unique<Walk>(*t->pass, t->parts, place ? second : first, place ? second_taken : taken);
                }
                if (go(*t, place, two && (under[place ^ 1] || next < sizes.size()))) through.push_back(std::move(t));
            }
            if (trial.segments) segments(through, unit);
            for (auto & t : through) t->pass->finish();
        } catch (...) {
            // the chip still works with buffers that nobody else keeps
            for (auto * list : {&under[0], &under[1]}) if (*list) through.push_back(std::move(*list));
            for (auto & t : through) for (id<MTLCommandBuffer> b : t->pass->sent) [b waitUntilCompleted];
            reader->finish();
            halts = rows;                                   // the next prompt must not take these for its own
            chat.stored = stored; chat.turn = turn;         // as after any failed check. What the chat knew is lost if more than one piece was under way
            throw;
        }
        reader->finish();
        halts = rows;
        if (wrong) std::rethrow_exception(wrong);
        // Model::finish counts the whole prompt, with one change of the place
        chat.stored = stored; chat.turn = turn ^ int(sizes.size()%2) ^ 1;
        return this->scores();
    }
    void segments(const std::vector<std::unique_ptr<Turn>> & turns, bool unit) {
        std::map<uint64_t, Segment> all;
        std::map<uint64_t, uint64_t> wanted;
        for (size_t i = 0; i < turns.size(); ++i) for (size_t k = 0; k < turns[i]->sent.size(); ++k) {
            id<MTLCommandBuffer> b = turns[i]->pass->sent.at(k);
            [b waitUntilCompleted];
            const auto & s = turns[i]->sent[k];
            auto & to = all[s.number] = {int(turns[i]->first), b.GPUStartTime, b.GPUEndTime};
            if (!s.product) continue;
            to.waits = true; to.asked = all.at(turns[i]->sent.at(k - 1).number).to; wanted[s.number] = s.product;
        }
        if (unit) {
            neural->lane.finish();
            const auto & times = neural->lane.times;
            const uint64_t last = neural->lane.count.signaledValue;         // of the last job
            for (const auto & [number, product] : wanted) { const auto & t = times.at(times.size() - 1 - size_t(last - product)); all[number].job_from = t.from; all[number].job_to = t.to; }
        }
        for (const auto & [number, s] : all) trial.segments->push_back(s);
    }
    int second_rows = 0;                    // what the second places have room for
    void room_for_two(int rows) {
        if (rows <= second_rows) return;
        need(!second_rows || trial.widest || !trial.pieces.empty(), "the room for the second piece has to be right at once");
        second_rows = std::max(rows, neural ? std::min(most, neural->most()) : most);
        const size_t n = size_t(second_rows);
        std::vector<std::pair<Span *, size_t>> list = {{&second.streams, n*STREAMS*WIDTH*F}, {&second.added, n*STREAMS*WIDTH*F}, {&second.owed, n*WIDTH*F}, {&second.amount, n*STREAMS*F}, {&second.next, n*STREAMS*F},
            {&second.input, n*WIDTH*F}, {&second.input16, n*WIDTH*F/2}, {&second.grams, n*WIDTH*F}, {&second.chosen, n*CHOSEN*F}};
        for (const auto & t : taken) list.push_back({&second_taken[t.first], n*WIDTH*F});
        plan(list);
        second.scratch = first.scratch; second.scores = first.scores;
        const size_t all = core::Places::SCRATCH*size_t(std::max(4, most/128)), need = n*(CHANNELS + VALUES*HEAD)*F;
        products = first.scratch + (all - need);
    }
    bool in_sets() const override { return true; }
    bool stops() const override { return false; }
    void set(Pass & pass, const Way & way, const core::Layer & l, const core::Places & all, int from, int rows, int turn, int tokens, Span lines) override {
        Places p = static_cast<const Places &>(all);
        const size_t at = size_t(from)*F;
        p.streams = p.streams + at*STREAMS*WIDTH; p.added = p.added + at*STREAMS*WIDTH; p.owed = p.owed + at*WIDTH; p.amount = p.amount + at*STREAMS; p.next = p.next + at*STREAMS;
        p.input = p.input + at*WIDTH; p.input16 = p.input16 + at*WIDTH/2; p.grams = p.grams + at*WIDTH; p.chosen = p.chosen + at*CHOSEN;
        p.guests[0] = {0, rows, tokens, turn, false}; p.lines = lines;
        way.encode(pass.e, l, p, rows);
    }
    bool asks() const override { return ngram; }
    bool states() const override { return true; }
    bool trees() const override { return false; }
    void stay(Chat & chat, int before, const std::vector<int> & path) override {
        if (!ngram) return;
        auto & text = static_cast<Talk &>(chat).text;
        for (size_t i = 0; i < path.size(); ++i) text[size_t(before) + i] = text[size_t(before + path[i])];
    }
    void text(Chat & chat, int at, const int32_t * tokens, int count) override {
        if (!ngram) return;
        auto & text = static_cast<Talk &>(chat).text;
        need(text.size() >= size_t(at), "the text of a chat is missing");
        text.resize(size_t(at));
        text.insert(text.end(), tokens, tokens + count);
    }
    void soon(const core::Chat & chat, const int32_t * tokens, int count) override {
        if (!ngram || count <= 0) return;
        const auto & text = static_cast<const Talk &>(chat).text;
        need(text.size() >= size_t(chat.stored), "the text of a chat is missing");
        const size_t old = size_t(std::min(2, chat.stored));            // a row belongs to a token and the two before it
        std::vector<int32_t> all(text.begin() + long(size_t(chat.stored) - old), text.begin() + chat.stored);
        all.insert(all.end(), tokens, tokens + count);
        grams->soon(all.data(), old, size_t(count));
    }
    void ahead(const int32_t * text, size_t from, size_t count) override { if (ngram && count) grams->soon(text, from, count); }
    size_t place() const override;
    void answer(const std::vector<Question> & list) override {
        for (const auto & q : list) {
            auto & text = static_cast<Talk *>(q.chat)->text;            // in rounds: with the last token known, which is not stored yet
            // behind a round: its tokens, the last one not stored yet. They can be there already, see Writer::next
            if (!q.chosen) this->text(*q.chat, int(q.check->stored), (const int32_t *) &q.lines[0].token, 1);
            else if (q.count) this->text(*q.chat, int(q.check->stored) + 1 - q.count, (const int32_t *) q.chosen, q.count);
            const size_t old = text.size() - 1, n = q.check->rows;
            if (!n) continue;
            for (size_t i = 1; i < n; ++i) { need(q.lines[i].parent == i - 1, "n-gram rows of a tree in rounds are not built"); text.push_back(int32_t(q.lines[i].token)); }
            grams->rows(text.data(), old, n, values(first.grams) + size_t(q.check->row)*WIDTH);
            text.resize(old + 1);
        }
    }
    // The last token chosen is the next check's first row, so its n-gram rows are wanted whatever the guesses will be
    void early(const std::vector<Question> & list) override {
        for (const auto & q : list) if (q.chosen && q.count) {
            auto & text = static_cast<Talk *>(q.chat)->text;
            this->text(*q.chat, int(q.check->stored) + 1 - q.count, (const int32_t *) q.chosen, q.count);
            grams->soon(text.data(), text.size() - 1, 1);
        }
    }
    void lend_states(core::Chat & chat, Span states) override { static_cast<Talk &>(chat).lie(*this, states); }
    Lent lend() override { return {&start, &end, table, &taken, first.scratch}; }
    void gather(Encoder & e, core::Chat & chat, Span record) override {
        const auto & talk = static_cast<Talk &>(chat);
        // Chat::turn is that of the check whose rows these are
        e.step("settle", "round_settle_rows", {record, talk.moves[talk.turn]}, groups(talk.entries, 8), LANES);
        if (whole) e.step("settle", "plain_attention_settle", {record, talk.tables[0]}, groups(whole, 8), LANES);
    }
};

// What a layer keeps in one of the two places: f(where it goes, its bytes)
template<class F> void kept_of(Keep & k, bool grams, int t, F f) {
    const auto page = [](size_t values) { return (values*4 + 16383)/16384*16384; };
    f(k.state[t], page(size_t(VALUES)*HEAD*HEAD)); f(k.window[t], page(size_t(WINDOW + ROWS)*CHANNELS)); f(k.keys[t], page(size_t(ROWS)*KEYS*HEAD)); f(k.values[t], page(size_t(ROWS)*VALUES*HEAD));
    f(k.gates[t], page(size_t(2)*ROWS*VALUES));
    if (grams) f(k.grams[t], page(size_t(GRAMS + ROWS)*STREAMS*WIDTH));
}
size_t Exp::place() const {
    size_t all = 0;
    Keep k;
    for (const auto & l : layers) if (!l.attention) kept_of(k, l.grams, 0, [&](Span &, size_t bytes) { all += bytes; });
    return all;
}
void Talk::lie(const Exp & model, Span to) {
    states = to;
    for (int t = 0; t < 2; ++t) {
        size_t at = to.at + size_t(t)*half;
        for (size_t i = 0; i < keep.size(); ++i) if (!model.layers[i].attention) kept_of(keep[i], model.layers[i].grams, t, [&](Span & s, size_t bytes) { s = {to.buffer, at}; at += bytes; });
    }
}
void Talk::forget() { Chat::forget(); text.clear(); if (states.buffer) memset((char *) states.buffer.contents + states.at, 0, 2*half); }

// A chat with memory of its own also has lists for a tree's accepted rows, behind its states. Rounds of a chain don't need them
Talk::Talk(Exp & model, bool own) : Chat(model.room), keep(model.layers.size()), half(model.place()) {
    int whole = 0;
    for (size_t i = 0; i < keep.size(); ++i) if (model.layers[i].attention) keep[i].at = uint32_t(size_t(whole++)*SHARE);
    if (!own) return;
    struct Move { uint64_t at, bytes; };
    std::vector<Move> list[2];
    Chat::own(model.engine, model.shelves);
    const size_t most = keep.size()*6*sizeof(Move);
    lie(model, {model.engine.room(2*half + 2*most), 0});
    for (size_t i = 0; i < keep.size(); ++i) for (int t = 0; t < 2 && !model.layers[i].attention; ++t) {
        auto & k = keep[i];
        const auto add = [&](Span s, size_t row, size_t before) { list[t].push_back({s.buffer.gpuAddress + s.at + before*row, row}); };
        add(k.window[t], CHANNELS*F, WINDOW); add(k.keys[t], KEYS*HEAD*F, 0); add(k.values[t], VALUES*HEAD*F, 0); add(k.gates[t], VALUES*F, 0); add(k.gates[t] + ROWS*VALUES*F, VALUES*F, 0);
        if (model.layers[i].grams) add(k.grams[t], STREAMS*WIDTH*F, GRAMS);
        kept_of(k, model.layers[i].grams, t, [&](Span & s, size_t bytes) { order.push_back({s.at, bytes}); });
    }
    entries = int(list[0].size());
    for (int t = 0; t < 2; ++t) { moves[t] = {states.buffer, 2*half + size_t(t)*most}; memcpy((char *) states.buffer.contents + moves[t].at, list[t].data(), list[t].size()*sizeof(Move)); }
    forget();
}
std::vector<std::pair<char *, size_t>> Talk::memory() const {
    std::vector<std::pair<char *, size_t>> list;
    for (const auto & [at, bytes] : order) list.push_back({(char *) states.buffer.contents + at, bytes});
    if (!held.empty()) {
        id<MTLBuffer> blocks = (id<MTLBuffer>) held[0];
        const size_t each = blocks.length/size_t((room + BLOCK - 1)/BLOCK);
        for (int b = 0; b*BLOCK < stored; ++b) list.push_back({(char *) blocks.contents + size_t(b)*each, each});
    }
    return list;
}
Known known({"qwen4exp", [](Engine & e, const std::string & path, int room, bool exact) { return std::make_unique<Exp>(e, path, room, exact); }});

}  // namespace
Neural * neural_of(Model & model) { auto * m = dynamic_cast<Exp *>(&model); return m ? m->neural.get() : nullptr; }
}  // namespace qwen4
