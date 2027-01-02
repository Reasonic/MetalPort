// Muse Glimmer on the engine: its plain ways, what a chat keeps, and the list of parts.
#include "muse.h"
#include "model.h"
#include "muse/long.h"
#include "plain.h"
#include "round.h"

namespace muse {
using namespace core;
using core::Chat;

namespace {
constexpr size_t F = 4;

Register r_embed({"muse.embed", "muse.embed.plain", false, 1, PIECE, false, {}, {"muse_plain_embed"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        e.step("embed", "muse_plain_embed", {l["token_embd"].data, p.lines, p.stream, p.owed}, groups(rows), LANES);
    }), 1e-4, 1 << 30, PIECE});

Register r_join({"muse.join", "muse.join.plain", false, 1, PIECE, false, {}, {"muse_plain_join", "muse_plain_half"}, always,
    steps([](Encoder & e, const Layer &, const Places & p, int rows) {
        e.step("join", "muse_plain_join", {p.stream, p.owed, p.post, p.norm, p.added, p.input}, groups(rows), LANES);
        if (!p.input16.buffer) return;
        e.wait();
        e.step("join.half", "muse_plain_half", {p.input, p.input16, p.factor, p.sums}, groups(rows, WIDTH/256), LANES);
    }), 1e-4, 1 << 30, PIECE});

Register r_attention({"muse.attention", "muse.attention.plain", false, 1, ROWS, false, {}, {"plain_product_Q4_K", "muse_plain_query", "muse_plain_store", "muse_plain_attention"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
        const Span q = piece(rows*ALL), k = piece(rows*FEW), v = piece(rows*FEW), gate = piece(rows*ALL), turned = piece(rows*ALL), out = piece(rows*ALL);
        product(e, "attention.q", l["attn_q"], p.input, WIDTH, q, ALL, rows);
        product(e, "attention.k", l["attn_k"], p.input, WIDTH, k, FEW, rows);
        product(e, "attention.v", l["attn_v"], p.input, WIDTH, v, FEW, rows);
        product(e, "attention.gate", l["attn_gate"], p.input, WIDTH, gate, ALL, rows);
        e.wait();
        struct { uint32_t at, window; } share[CHATS];
        auto each = [&](auto f) {
            for (int i = 0; i < p.chats; ++i) {
                const auto & g = p.guests[i];
                share[i] = {p.keep[i].at, l.window};
                e.chat(i);
                f(i, g.rows, size_t(g.row)*ALL*F, size_t(g.row)*FEW*F, p.lines + size_t(g.row)*sizeof(Line));
            }
        };
        each([&](int i, int n, size_t all, size_t few, Span lines) {
            e.step("attention.query", "muse_plain_query", {q + all, l["attn_q_norm"].data, lines, turned + all}, groups(HEADS, n), LANES, share[i]);
            e.step("attention.store", "muse_plain_store", {k + few, v + few, l["attn_k_norm"].data, lines, p.keep[i].table}, groups(SHARED, n), LANES, share[i]);
        });
        e.wait();
        each([&](int i, int n, size_t all, size_t, Span lines) {
            e.step("attention.look", "muse_plain_attention", {turned + all, p.keep[i].table, gate + all, lines, out + all}, groups(HEADS, n), LANES, share[i]);
        });
        e.chat(-1);
        e.wait();
        product(e, "attention.output", l["attn_output"], out, ALL, p.owed, WIDTH, rows);
    }), 1e-4});

Register r_feed({"muse.feed", "muse.feed.plain", false, 1, ROWS, false, {}, {"plain_product_Q4_K", "muse_plain_glu"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const Span gate = piece(rows*INNER), up = piece(rows*INNER), both = piece(rows*INNER);
        product(e, "feed.gate", l["ffn_gate"], p.input, WIDTH, gate, INNER, rows);
        product(e, "feed.up", l["ffn_up"], p.input, WIDTH, up, INNER, rows);
        e.wait();
        e.step("feed.glu", "muse_plain_glu", {gate, up, both}, groups(rows), LANES);
        e.wait();
        product(e, "feed.down", l["ffn_down"], both, INNER, p.owed, WIDTH, rows);
    }), 1e-4});

Register r_table({"muse.table", "muse.table.plain", false, 1, ROWS, false, {}, {"plain_product_Q4_K", "muse_plain_limit"}, always,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        product(e, "table", l["output"], p.input, WIDTH, p.scores, TOKENS, rows);
        if (p.raw) return;
        e.wait();
        e.step("table.limit", "muse_plain_limit", {p.scores}, groups((TOKENS + 255)/256, rows), LANES);
    }), 1e-4});

// Two shelves, as in muse.h: the layers that see everything (3, 7, ...), and those with a window.
struct Talk : Chat {
    using Chat::Chat;
    Keep keep(int layer) const {
        const bool whole = layer%4 == 3;
        return {tables[whole ? 0 : 1], uint32_t(size_t(whole ? layer/4 : layer - layer/4)*SHARE)};
    }
    std::vector<std::pair<char *, size_t>> memory() const override {       // its own: layer by layer, block by block
        std::vector<std::pair<char *, size_t>> list;
        for (int layer = 0; layer < LAYERS; ++layer) {
            const auto k = keep(layer);
            const auto * to = (const uint64_t *) ((const char *) k.table.buffer.contents + k.table.at);
            id<MTLBuffer> blocks = (id<MTLBuffer>) held[layer%4 == 3 ? 0 : 1];
            for (int b = 0; b*BLOCK < stored; ++b) list.push_back({(char *) blocks.contents + (to[b] - blocks.gpuAddress) + k.at, SHARE});
        }
        return list;
    }
};

struct Glimmer : Model {
    Layer start, layers[LAYERS], end;
    const Choice * embed, * join[LAYERS + 1], * attention[LAYERS], * feed[LAYERS], * table;
    int depth = LAYERS;                     // layers of a check. Fewer only while kernels are prepared
    Places first;                           // where a check starts
    std::unique_ptr<Long> whole;            // long prompts with all units of the chip
    Span streams;                           // what the draft reads of a long piece
    std::map<int, Span> taken;              // layers whose input (the stream before their attention) the draft reads, and its places for it [ROWS][WIDTH]

    Glimmer(Engine & engine, const std::string & path, int room, bool exact) : Model(engine, path, room, exact) {
        expect("muse-glimmer.", {{"block_count", LAYERS}, {"embedding_length", WIDTH}, {"feed_forward_length", INNER}, {"attention.head_count", HEADS}, {"attention.head_count_kv", SHARED},
            {"attention.key_length", HEAD}, {"attention.value_length", HEAD}, {"attention.sliding_window", WINDOW}, {"attention.layer_norm_rms_epsilon", PRE}, {"rope.freq_base", ROPE},
            {"rope.dimension_count", HEAD}, {"logit_scale", SCALE}, {"final_logit_softcapping", CAP}, {"rope.freq_base_swa", ROPE}});
        std::vector<double> windows;
        for (int i = 0; i < LAYERS; ++i) windows.push_back(i%4 != 3);
        expect("muse-glimmer.", "attention.sliding_window_pattern", windows);
        no_more({"token_embd.", "output"}, LAYERS);
        shelves = {{LAYERS/4*SHARE/BLOCK, 0}, {(LAYERS - LAYERS/4)*SHARE/BLOCK, WINDOW}};
        std::vector<core::Layer *> all;
        for (auto & l : layers) all.push_back(&l);
        fill({}, start, "token_embd");
        fill(all, end, "output");
        agree({&start}, {{"token_embd", {WIDTH, TOKENS}, "Q4_K"}});
        agree({&end}, {{"output", {WIDTH, TOKENS}, "Q4_K"}, {"output_norm", {WIDTH}, "F32"}});
        constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
        agree(all, {{"attn_q", {WIDTH, ALL}, "Q4_K"}, {"attn_k", {WIDTH, FEW}, "Q4_K"}, {"attn_v", {WIDTH, FEW}, "Q4_K"}, {"attn_gate", {WIDTH, ALL}, "Q4_K"}, {"attn_output", {ALL, WIDTH}, "Q4_K"},
            {"ffn_gate", {WIDTH, INNER}, "Q4_K"}, {"ffn_up", {WIDTH, INNER}, "Q4_K"}, {"ffn_down", {INNER, WIDTH}, "Q4_K"}, {"attn_norm", {WIDTH}, "F32"}, {"ffn_norm", {WIDTH}, "F32"},
            {"post_attention_norm", {WIDTH}, "F32"}, {"post_ffw_norm", {WIDTH}, "F32"}, {"attn_q_norm", {HEAD}, "F32"}, {"attn_k_norm", {HEAD}, "F32"}});
        engine.enough(filled);
        embed = choose("muse.embed", start);
        load(start);
        join[LAYERS] = choose("muse.join", end);
        table = choose("muse.table", end);
        load(end);
        for (int i = 0; i < LAYERS; ++i) {
            auto & l = layers[i];
            l.window = i%4 != 3;
            join[i] = choose("muse.join", l);
            attention[i] = choose("muse.attention", l);
            feed[i] = choose("muse.feed", l);
            if (i == 3) {               // two kinds of layers, and all of both are usually done in the same ways: so their kernels can be made while the weights load
                settle({table});
                const size_t n = size_t(most), row = WIDTH*F;
                plan({{&first.stream, n*row}, {&first.added, n*row}, {&first.owed, n*row}, {&first.input, n*row}, {&first.input16, n*row/2}, {&first.factor, n*F}, {&first.sums, n*row/256},
                    {&first.scores, size_t(ROWS)*TOKENS*F}, {&first.scratch, core::Places::SCRATCH*(most > ROWS ? 4 : 1)}});
                depth = 4; walk(); depth = LAYERS;
            }
            load(l);
        }
        settle({table});
        for (int i = 4; i < LAYERS; ++i) if (!join[i]->like(*join[i%4]) || !attention[i]->like(*attention[i%4]) || !feed[i]->like(*feed[i%4])) { walk(); break; }
        if (wished(0) != NEVER || wished(1) != NEVER) together();      // now, or the first long prompt would pay for it
    }
    std::unique_ptr<Chat> chat(bool own) override {
        auto c = std::make_unique<Talk>(room);
        if (own) c->own(engine, shelves);
        return c;
    }
    int vocabulary() const override { return TOKENS; }
    Span score_place() const override { return first.scores; }
    // CORE_LONG_ROWS=up,down,late: see Split in muse/long.h
    Long * together() {
        if (whole) return whole.get();
        if (exact || !Long::fits(layers[0], end)) return nullptr;
        Split split;
        split.models = engine.models;
        if (split.models.empty() || engine.chip.unit) split.up = split.down = 0;       // the M5's processor was the slowest of the three with any useful share
        if (const char * v = getenv("CORE_LONG_ROWS")) need(sscanf(v, "%d,%d,%d", &split.up, &split.down, &split.late) >= 2, "CORE_LONG_ROWS=up,down,late");
        whole = std::make_unique<Long>(engine, start, layers, LAYERS, end, split);
        return whole.get();
    }
    // Which way for which number of tokens, for each kind of chip: the one place where that is decided. Shorter pieces: the sizes of the parts' ways decide.
    // Measured with t_muse_read. M4 Max, GPU pieces against all units: 120 tokens 560 and 505 ms, 140 668 and 625, 190 888 and 655, 1,000 4,606 and 1,929. Behind 2,000 stored
    // tokens 120 559 and 533, 140 667 and 659, 160 741 and 684, 200 923 and 731, 1,000 4,612 and 1,936: but what counts is the
    // time after a rest, as before most questions. After 5 s, weights asked for again meanwhile (resident.h): 130 tokens 659 and 690, 160 766 and 683, 200 943 and 717. Behind 2,000 stored tokens 684 and 728,
    // 789 and 732, 978 and 748. Calculated from that: both are level at 138 tokens, and at 143 behind stored ones. So 140 and 145. Close enough to stock on plain text: perplexity
    // t_muse_nll, single places t_muse_behind. Answers inside chats, M4 Max: +0.07%
    // perplexity against stock in one go and +0.04% turn by turn, but in one go further from it than llama.cpp's fast mode (mean KL 8.8e-4 and 7.8e-4). CORE_LONG=N: from N tokens on in both cases. CORE_LONG=N,M: M behind stored ones.
    // M5 with 10 GPU cores, GPU pieces against GPU and Neural Engine, 1 January 2027, without rest: 335 tokens 922 and 942 ms, 400 1,075 and 1,101, 512 1,312 and 1,164, 700 1,807 and 1,755; behind 1,000 stored
    // tokens 400 1,117 and 1,137, 512 1,398 and 1,214. After 5 s of rest 400 1,125 and 1,139, 512 1,324 and 1,218. So 512 in both cases, and nothing between 400 and 512 was measured. Against stock, with 2 standard errors:
    // perplexity at 1,024 tokens +0.36%, at 3,072 +0.27%, answers inside 12 chats +0.20% in one go and +0.22% turn by turn (limit 1%; the first 16 tokens of an answer turn by turn are clearly a little worse than with
    // llama.cpp's fast mode). Not tested: sampled answers, chats that drop earlier reasoning, answers beyond 256 tokens, prompts above 4,096. M5 Pro and Max have more GPU beside the same Neural Engine: not measured, so never
    bool can_together() const override { return !exact && Long::fits(layers[0], end); }
    // How a prompt of more than 256 tokens is divided for the matrix unit: what a piece takes is no straight line (see TILES8). 340 tokens as 192 + 148 instead of 256 + 84.
    // Milliseconds of a piece at the beginning of a chat, M5, 1 January 2027, from up to so many rows; each row less saves about 0.7. Other chips with a unit should have the same steps
    int first_of(int left) const override {
        static constexpr struct { int rows; double ms; } TIMES[] = {{16, 104}, {32, 127}, {48, 203}, {64, 223}, {80, 273}, {96, 285}, {128, 341}, {144, 401}, {160, 429}, {192, 482}, {208, 590}, {240, 609}, {256, 652}};
        constexpr int FAR = 4*PIECE;
        constexpr double EACH = 5, WORTH = 10;  // ms of a piece beside the chip's work, and what another division than 256 first has to save: 405 tokens as 240 + 165 were 8 ms slower, not 1 faster
        if (!engine.chip.unit || exact || most < PIECE || left > FAR) return most;
        static const std::vector<int> first = [] {
            std::vector<double> best(FAR + 1, 0), plain(FAR + 1, 0); std::vector<int> first(FAR + 1, 0);
            for (int n = 1; n <= FAR; ++n) {
                best[size_t(n)] = 1e9;
                for (const auto & t : TIMES) {
                    const int take = std::min(n, t.rows);
                    const double ms = t.ms - 0.7*(t.rows - take) + EACH + best[size_t(n - take)];
                    if (ms <= best[size_t(n)]) { best[size_t(n)] = ms; first[size_t(n)] = take; }
                    plain[size_t(n)] = ms - best[size_t(n - take)] + plain[size_t(n - take)];         // of the last one: 256 first, or all
                    if (take == n) break;
                }
                if (best[size_t(n)] > plain[size_t(n)] - WORTH) first[size_t(n)] = std::min(n, PIECE);
            }
            return first;
        }();
        return first[size_t(left)];
    }
    // Until the Neural Engine's models are loaded, the GPU answers alone: the system can need half a minute for them. So this can change between two pieces of a prompt, once to fewer tokens, and back to never for ten minutes if the Neural Engine fails
    int together_from(int stored) const override { return whole && whole->works() ? wished(stored) : NEVER; }
    int wished(int stored) const {
        if (!can_together()) return NEVER;
        const bool unit = engine.chip.unit, on = !engine.models.empty() && (unit ? engine.chip.cores > 0 && engine.chip.cores <= 10 : core::cores_ready());
        int first = !on ? NEVER : unit ? 512 : 140, behind = !on ? NEVER : unit ? 512 : 145;
        if (const char * v = getenv("CORE_LONG")) if (sscanf(v, "%d,%d", &first, &behind) == 1) behind = first;
        return std::max(1, stored ? behind : first);
    }
    const float * read_together(Chat & chat, const int32_t * tokens, int n, int scores, const Follow & follow, const Stop & stop) override {
        need(together(), "this model has no long prompts");
        const auto & talk = static_cast<const Talk &>(chat);
        Store store{[&](int layer) { return talk.keep(layer); }, talk.held, chat.stored, {}, std::min(n, follow.from), stop};
        const size_t rows = follow.steps ? size_t(n - store.from) : 0, each = rows*WIDTH*F;
        if (rows) {
            if (!streams.buffer || streams.buffer.length < each*taken.size()) streams = {engine.room(each*taken.size()), 0};
            size_t i = 0;
            for (const auto & t : taken) store.taken[t.first] = streams + each*i++;
        }
        const float * s = whole->read(store, tokens, n, scores);
        if (s && rows) behind(chat, store.from, int(rows), store.taken, follow);
        return s;
    }
    bool can_guess() const override { return true; }        // keys and values of wrong guesses are overwritten
    Lent lend() override { return {&start, &end, table, &taken}; }
    void gather(Encoder & e, core::Chat & chat, Span record) override {
        const auto & talk = static_cast<Talk &>(chat);
        struct { uint32_t block, bytes; } const size = {BLOCK, HEAD*2};
        const int all = LAYERS/4;
        for (int layer : {0, 3}) e.step("settle", "round_settle", {record, talk.keep(layer).table}, groups(1, layer ? all : LAYERS - all), {2*SHARED, 1, 1}, size);       // one layer of each kind: both begin their blocks
    }
    void hold(const std::vector<Part> & parts, std::vector<id<MTLResource>> & list) override { for (const auto & p : parts) list.insert(list.end(), p.chat->held.begin(), p.chat->held.end()); }

    void encode(Pass & pass, const std::vector<Part> & parts, const core::Places & guests) override {
        Places p = first;
        std::copy(guests.guests, guests.guests + CHATS, p.guests);
        p.chats = guests.chats; p.lines = guests.lines;
        const int rows = pass.rows;
        // Of a piece of a prompt only the last rows give scores, and behind the last attention no row sees another. So the last feed-forward is for those alone
        const bool few = !exact && !watch && rows > ROWS && pass.wanted < rows;
        int skipped = 0;                        // rows that are left out from here on
        auto skip = [&](Places & p) {
            skipped = rows - pass.wanted; const size_t n = size_t(skipped);
            p.stream = p.stream + n*WIDTH*F; p.owed = p.owed + n*WIDTH*F; p.input = p.input + n*WIDTH*F; p.input16 = p.input16 + n*WIDTH*F/2; p.factor = p.factor + n*F; p.sums = p.sums + n*(WIDTH/256)*F;
        };
        pass.beside = [&](Encoder & e) {
            for (size_t c = 0; c < parts.size(); ++c) {
                const auto & talk = static_cast<Talk &>(*parts[c].chat);
                e.chat(int(c));
                for (const auto & z : blanks) blank(e, talk.keep(z.layer).table, z.layers, z.stretches, z.how);
            }
        };
        pass.part(embed, start, p);
        auto before = [&](const Choice * next, const Choice * joined, const Layer & l, const Tensor & post, const Tensor & norm, Span to = {}) {
            const size_t gone = size_t(skipped)*WIDTH*F;
            p.added = to.buffer ? to : (p.stream.buffer == first.stream.buffer && p.stream.at == first.stream.at + gone ? first.added : first.stream) + gone;
            p.post = post.data; p.norm = norm.data;
            const Way * w = next->at[next == table || skipped ? pass.wanted : rows];
            p.input16.buffer = w && w->input16 ? first.input16.buffer : nil;
            pass.part(joined, l, p, skipped);
            p.stream = p.added;
        };
        for (int i = 0; i < depth; ++i) {
            const auto & l = layers[i];
            p.second = false;
            const auto wanted = taken.find(i);
            before(attention[i], join[i], l, layers[std::max(0, i - 1)]["post_ffw_norm"], l["attn_norm"], wanted == taken.end() ? Span{} : wanted->second);
            if (i) pass.show("l_out", i - 1, p.stream, WIDTH);
            pass.show("attn_norm", i, p.input, WIDTH);
            for (size_t c = 0; c < parts.size(); ++c) p.keep[c] = static_cast<Talk *>(parts[c].chat)->keep(i);
            pass.part(attention[i], l, p);
            pass.show("attn_o_proj", i, p.owed, WIDTH);
            if (i == LAYERS - 1 && pass.silent) return;            // what follows, no later token sees
            if (few && i == depth - 1) skip(p);
            p.second = true;
            before(feed[i], join[i], l, l["post_attention_norm"], l["ffn_norm"]);
            pass.show("ffn_inp", i, p.stream, WIDTH);
            pass.show("ffn_norm", i, p.input, WIDTH);
            pass.part(feed[i], l, p, skipped);
            pass.show("ffn_out", i, p.owed, WIDTH);
        }
        p.second = false;
        before(table, join[LAYERS], end, layers[LAYERS - 1]["post_ffw_norm"], end["output_norm"]);
        pass.show("l_out", LAYERS - 1, p.stream, WIDTH);
        pass.show("result_norm", -1, p.input, WIDTH);
        if (!skipped) skip(p);
        pass.part(table, end, p, true);
    }
};
Known known({"muse-glimmer", [](Engine & e, const std::string & path, int room, bool exact) { return std::make_unique<Glimmer>(e, path, room, exact); }});

}  // namespace
// For tests. It waits for the Neural Engine's models: before they are there, the engine reads long prompts another way, and a test would measure that
Long * long_of(Model & model) { auto * m = dynamic_cast<Glimmer *>(&model); Long * l = m ? m->together() : nullptr; if (l) l->settle(); return l; }
}  // namespace muse
