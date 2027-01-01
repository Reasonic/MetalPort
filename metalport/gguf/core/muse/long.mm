#include "long.h"
#include <chrono>
#include <cmath>
#include <cstring>

namespace muse {
using core::need, core::Passes;

constexpr int STRIPE = 64, PART = 1024, QUERY = HEADS*HEAD, SMALL = SHARED*HEAD;       // tokens of a tile, and of a piece
struct Args { int K, M, N, row, pitch, first, window; float pre = PRE, post = POST; };       // as in long.metal
struct Part { int K, M, N, most, group, row, pitch; };
struct Unit { int K, M, N, most, group, row, pitch, lines; };      // as in long_unit.metal
static int whole(int n) { return (n + STRIPE - 1)/STRIPE*STRIPE; }
static const MTLSize lanes = MTLSizeMake(32, 1, 1);
static MTLSize each(int n) { return MTLSizeMake(NSUInteger(n), 1, 1); }
static MTLSize grid(int a, int b) { return MTLSizeMake(NSUInteger(a), NSUInteger(b), 1); }

Span Long::room_for(size_t bytes) {      // tracked by Metal, as the submissions of a prompt overlap
    id<MTLBuffer> b = [engine.chip.device newBufferWithLength:(bytes + 16383)/16384*16384 options:MTLResourceStorageModeShared];
    if (!b) core::fail("no memory for %.1f MB", double(bytes)/1e6);
    return {b, 0};
}
Long::Weight Long::load(const std::string & name, const char * order) {
    const auto it = file.tensors.find(name + ".weight");
    if (it == file.tensors.end() || it->second.type != "Q4_K") core::fail("need %s in Q4_K", name.c_str());
    Weight w;
    w.K = int(it->second.ne[0]); w.M = int(it->second.ne[1]);
    std::vector<uint8_t> bytes(it->second.bytes);
    file.read(it->second, bytes.data());
    const auto & all = core::orders();
    const auto way = std::find_if(all.begin(), all.end(), [&](const auto & o) { return !strcmp(o.name, order); });
    if (way == all.end()) {             // as it is in the file
        w.data = {engine.room(bytes.size()), 0};
        memcpy(w.data.buffer.contents, bytes.data(), bytes.size());
        return w;
    }
    const core::Tensor t{{}, "Q4_K", {w.K, w.M, 1}, order};
    need(way->fits(t, bytes.data()), "a block with several scales");
    w.data = {engine.room(way->bytes(t)), 0};
    way->make(engine.chip, t, bytes.data(), (uint8_t *) w.data.buffer.contents);
    // A row's largest weight is 127 in INT8.
    w.scales = {engine.room(size_t(w.M)*4), 0};
    auto * scales = (float *) w.scales.buffer.contents;
    const size_t blocks = size_t(w.K)/256;
    for (size_t m = 0; m < size_t(w.M); ++m) {          // from the file's blocks: scale and minimum in FP16, then a factor of 6 bits for each. All eight groups have the same, as the order needs
        float top = 1e-30f;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t * at = bytes.data() + (m*blocks + b)*144;
            __fp16 pair[2];
            memcpy(pair, at, 4);
            const float scale = float(pair[0])*float(at[4] & 63), least = float(pair[1])*float(at[8] & 63);
            top = std::max({top, std::abs(least), std::abs(15*scale - least)});
        }
        scales[m] = top/127;
    }
    return w;
}
Span Long::plain(const std::string & name) {
    const auto it = file.tensors.find(name + ".weight");
    if (it == file.tensors.end() || it->second.type != "F32") core::fail("need %s in F32", name.c_str());
    Span s{engine.room(it->second.bytes), 0};
    file.read(it->second, s.buffer.contents);
    return s;
}

static std::vector<int> sizes_of(int n, int small, int count) {        // pieces of a prompt. small: tokens of the next smaller model, which saves time at the end of a prompt
    std::vector<int> all;
    const int rest = n%PART;
    if (small && n > small && (n <= 2*small || (rest >= 128 && rest <= 2*small - PART))) {
        for (; n > 2*small; n -= PART) all.push_back(PART);
        all.push_back((n/2 + 63)/64*64);
        all.push_back(n - all.back());
    } else for (; n > 0; n -= PART) all.push_back(std::min(n, PART));
    need(int(all.size()) <= count, "too many pieces");
    return all;
}

Long::Long(core::Engine & engine, const std::string & path, int count, int room, const Split & split)
    : engine(engine), file(path), layers(size_t(count)), room(whole(room)), late(split.late), unit(engine.chip.unit), neural(engine.chip.device), cores(engine.chip.device) {
    for (const auto & [key, value] : std::map<std::string, double>{{"block_count", LAYERS}, {"embedding_length", WIDTH}, {"feed_forward_length", INNER}, {"attention.head_count", HEADS},
            {"attention.head_count_kv", SHARED}, {"attention.key_length", HEAD}, {"attention.sliding_window", WINDOW}}) {
        const auto it = file.numbers.find("muse-glimmer." + key);
        if (it == file.numbers.end() || it->second != value) core::fail("this engine doesn't fit the model: %s", key.c_str());
    }
    need(count > 0 && count <= LAYERS, "number of layers");
    table = load("token_embd", "file"); output = load("output"); output_norm = plain("output_norm");
    for (int i = 0; i < count; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        layers[size_t(i)] = {load(b + "attn_q"), load(b + "attn_k"), load(b + "attn_v"), load(b + "attn_gate"), load(b + "attn_output"), load(b + "ffn_gate"), load(b + "ffn_up"), load(b + "ffn_down"),
            plain(b + "attn_norm"), plain(b + "post_attention_norm"), plain(b + "attn_q_norm"), plain(b + "attn_k_norm"), plain(b + "ffn_norm"), plain(b + "post_ffw_norm"),
            room_for(size_t(this->room)*HEAD*SHARED*2*2)};
    }
    constexpr size_t N = PART;
    for (int at = 0; at < this->room + PART; at += PART) pieces.push_back({0, 0, room_for(N*WIDTH*4), room_for(N*WIDTH*4)});       // one more, as the last two can be halves
    scores = room_for(size_t(ROWS)*TOKENS*4);
    tiles = room_for(N*WIDTH*2); q = room_for(N*QUERY*4); k = room_for(N*SMALL*4); v = room_for(N*SMALL*4); gate = room_for(N*QUERY*4); queries = room_for(N*QUERY*2); seen = room_for(N*QUERY*4);
    wide = room_for(N*INNER*2);
    const auto half = [&](size_t K, size_t M) { return room_for(K*M*2); };
    own_q = half(WIDTH, QUERY); own_k = half(WIDTH, SMALL); own_v = half(WIDTH, SMALL); own_gate = half(WIDTH, QUERY); own_out = half(QUERY, WIDTH);

    // Who has which rows: the GPU the first ones, then the Neural Engine, then the processor.
    kinds[0].K = WIDTH; kinds[0].M = INNER; kinds[0].most = 64;
    kinds[1].K = INNER; kinds[1].M = WIDTH; kinds[1].most = 128;
    for (int i = 0; i < 2; ++i) {
        auto & kind = kinds[i];
        kind.cores = core::cores_ready() ? (i ? split.down : split.up) : 0;
        need(kind.cores >= 0 && kind.cores <= kind.M && kind.cores%32 == 0, "rows of the processor");
        if (!split.models.empty()) for (const char * size : {"-128", "-256", "-384", "-512", "-small", ""}) {
            Size s;
            if (!s.model.load(split.models + "/" + std::to_string(kind.K) + "x" + std::to_string(kind.M) + size + ".mlmodelc")) continue;
            s.N = s.model.N; s.neural = s.model.M; s.graphics = kind.M - kind.cores - s.neural;
            need(s.model.K == kind.K && s.graphics >= 0 && s.graphics%(unit ? 64 : 32) == 0 && s.neural%32 == 0 && (!kind.whole || kind.whole == s.model.whole), "the Neural Engine's models");
            kind.whole = s.model.whole; kind.widest = std::max(kind.widest, s.neural); kind.graphics = std::max(kind.graphics, s.graphics);
            kind.sizes.push_back(s);
        }
        need(split.models.empty() || (!kind.sizes.empty() && kind.sizes.back().N == PART), "no models for the Neural Engine in this folder");
        if (kind.sizes.empty()) { Size s; s.N = PART; s.graphics = kind.graphics = kind.M - kind.cores; kind.sizes.push_back(s); }
    }
    for (auto & set : rows) for (int i = 0; i < 3; ++i) {
        const auto & kind = kinds[i/2];
        if (kind.whole) { set[i].lines = core::Shared::make(engine.chip.device, kind.whole, kind.K, true); need(bool(set[i].lines), "shared memory"); }
        if (kind.cores) set[i].panels = room_for(size_t(kind.cores)*size_t(kind.K));
        if (kind.graphics) set[i].graphics = half(size_t(kind.K), size_t(kind.graphics));
    }
}

void Long::product(Passes & p, const char * name, int K, int rows, Span half, Span x, int n, Span out, int pitch) {
    const int stripes = whole(n)/STRIPE;
    for (int s = 0; s < stripes; s += 4)        // 256 tokens with all weights, so that their inputs stay in the cache
        p.step(name, "long_product", {half, x + size_t(s)*STRIPE*size_t(K)*2, out + size_t(s)*STRIPE*size_t(pitch)*4}, MTLSizeMake(NSUInteger(std::min(4, stripes - s)), NSUInteger(rows/32), 1),
            MTLSizeMake(32, 1, 1), Args{K, rows, n, 0, pitch, 0, 0});
}

void Long::unpack(Passes & p, const Weight & w, int rows, Span to) {
    if (unit) p.step("weights, INT8", "long_rows", {w.data, w.scales, to}, grid(w.K/256, rows/16), lanes, Part{w.K, rows, 0, 0, 0, 0, w.M});
    else p.step("weights, FP16", "long_unpack", {w.data, to}, grid(w.K/256, rows/16), lanes, Args{w.K, rows, 0, 0, w.M, 0, 0});
}
void Long::ready_inputs(Passes & p, int K, int most, Inputs & s, Span x, Span codes, int n, bool panels) {
    const bool one = K <= 8192;         // one list of large columns for all tokens
    const Part a{K, 0, n, most, one ? PART : 128, 0, 0};
    const size_t k = size_t(K), N = PART;
    const auto once = [&](Span & to, size_t bytes) { if (!to.buffer) to = room_for(bytes); };
    once(s.sizes, N*4); once(s.classes, 8*k*2); once(s.bits, 8*k/8); once(s.list, size_t(8*most)*4); once(s.large, N*size_t(most)*2); once(s.steps, N*8);
    if (panels) once(s.panels, N*k);
    p.step("inputs", "long_sizes", {x, s.sizes}, each(n), lanes, a);
    p.wait();
    p.step("inputs", "long_peaks", {x, s.sizes, s.classes}, grid(K/256, (n + 127)/128), lanes, a);
    p.wait();
    if (one) { p.step("inputs", "long_widest", {s.classes}, each(K/256), MTLSizeMake(64, 1, 1), a); p.wait(); }
    p.step("inputs", "long_pick", {s.classes, s.bits, s.list}, each(one ? 1 : (n + 127)/128), lanes, a);
    p.wait();
    p.step("inputs", panels ? "long_codes_panels" : "long_codes", {x, s.bits, s.list, codes, s.large, s.steps, s.panels}, each(n), lanes, a);
}
void Long::columns(Passes & p, const Weight & w, const Inputs & in, int most, int n, int rows, int from, Span & apart) {
    const bool one = w.K <= 8192;
    if (!apart.buffer) apart = room_for(size_t((one ? 1 : 8)*w.M*most)*2);
    p.step("large columns", "long_apart", {w.data, in.list, w.scales, apart}, each(rows), lanes, Part{w.K, rows, n, most, one ? PART : 128, from, w.M});
}
void Long::unit_product(Passes & p, const char * name, const Weight & w, const Inputs & in, int most, Span codes, Span lines, Span apart, int rows, int n, Span out, int pitch) {
    const bool one = w.K <= 8192;
    const int T = one ? 256 : 128, R = one ? 32 : 64;       // 4 SIMD groups
    p.step(name, one ? "long_unit_256_32_4" : "long_unit_128_64_4", {lines, codes, apart, in.large, in.steps, w.scales, out}, each((n + T - 1)/T*(rows/R)), MTLSizeMake(128, 1, 1),
        Unit{w.K, rows, n, most, one ? PART : 128, 0, pitch, 0});
}

// A layer's weights of one product, for the units that share it.
void Long::ready_rows(Passes & p, const Kind & kind, const Weight & w, Rows & to) {
    const int end = kind.M - kind.cores;
    if (kind.graphics) unpack(p, w, kind.graphics, to.graphics);
    if (kind.whole) p.step("weights, INT8", "long_rows", {w.data, w.scales, to.lines.span + size_t(kind.whole - kind.widest)*size_t(kind.K)}, grid(kind.K/256, kind.widest/16), lanes, Part{kind.K, kind.widest, 0, 0, 0, end - kind.widest, kind.M});
    if (kind.cores) p.step("weights, INT8", "long_rows_panels", {w.data, w.scales, to.panels}, grid(kind.K/256, kind.cores/16), lanes, Part{kind.K, kind.cores, 0, 0, 0, end, kind.M});
}

// Gives products with the same inputs (in tiles) to all units. The GPU's own rows follow behind the cut.
void Long::give(Passes & p, Kind & kind, Slot & s, Span x, int n, std::initializer_list<std::pair<const Weight *, Rows *>> products) {
    s.n = n; s.size = nullptr; s.neural = s.cores = 0;
    for (const auto & size : kind.sizes) if (size.N >= n && !s.size) s.size = &size;
    const Size & size = *s.size;
    const int K = kind.K, all = whole(n);
    const size_t N = PART;
    const bool shared = size.neural || kind.cores || unit;
    const auto once = [&](Span & to, size_t bytes) { if (!to.buffer) to = room_for(bytes); };
    if (shared) {
        auto & codes = s.codes[size.N];
        if (!codes) { codes = core::Shared::make(engine.chip.device, size.N, K, true); need(bool(codes), "shared memory"); }
        ready_inputs(p, K, kind.most, s, x, codes.span, n, kind.cores > 0);
        const uint64_t ready = p.give();
        int i = 0;
        for (const auto & product : products) {
            auto & sums = s.sums[i++];
            const Rows * w = product.second;
            if (size.neural) {
                auto & y = sums.neural[size.N];
                if (!y) { y = core::Shared::make(engine.chip.device, size.N, size.neural, false); need(bool(y), "shared memory"); }
                s.neural = neural.add(p.count, ready, [this, &size, &codes, w, &y] { if (size.model.run(codes, w->lines, y)) ++neural_products; else ++failed; });
            }
            if (kind.cores) {
                once(sums.cores, N*size_t(kind.cores)*2);
                const auto * from = (const int8_t *) s.panels.buffer.contents, * rows = (const int8_t *) w->panels.buffer.contents;
                auto * to = (__fp16 *) sums.cores.buffer.contents;
                const int count = kind.cores;
                s.cores = cores.add(p.count, ready, [=] { core::cores_product(K, count, all, from, rows, to); });
            }
        }
    }
    if (!shared) p.wait();
    int i = 0;
    for (const auto & product : products) {
        auto & sums = s.sums[i++];
        const Weight & w = *product.first;
        const int end = kind.M - kind.cores;
        if (size.neural) columns(p, w, s, kind.most, n, size.neural, end - size.neural, sums.apart_neural);
        if (kind.cores) columns(p, w, s, kind.most, n, kind.cores, end, sums.apart_cores);
        if (unit && size.graphics) columns(p, w, s, kind.most, n, size.graphics, 0, sums.apart_graphics);
    }
}
void Long::take(Passes & p, const Slot & s) {
    if (s.neural) p.take(neural, s.neural);
    if (s.cores) p.take(cores, s.cores);
}

void Long::attention(Passes & p, int number, Piece & c) {
    const Layer & l = layers[size_t(number)];
    const int n = c.n;
    if (unit) {
        if (!look_codes.buffer) { look_codes = room_for(size_t(PART)*WIDTH); answer_codes = room_for(size_t(PART)*QUERY); }
        ready_inputs(p, WIDTH, 64, look, tiles, look_codes, n, false);
        p.wait();
        const std::tuple<const Weight *, Span, Span, const char *> all[] = {{&l.q, own_q, q, "q and gate"}, {&l.gate, own_gate, gate, "q and gate"}, {&l.k, own_k, k, "k and v"}, {&l.v, own_v, v, "k and v"}};
        int i = 0;
        for (const auto & [w, lines, out, name] : all) columns(p, *w, look, 64, n, w->M, 0, apart[i++]);
        p.wait();
        i = 0;
        for (const auto & [w, lines, out, name] : all) unit_product(p, name, *w, look, 64, look_codes, lines, apart[i++], w->M, n, out, w->M);
    } else {
        product(p, "q and gate", WIDTH, QUERY, own_q, tiles, n, q, QUERY); product(p, "q and gate", WIDTH, QUERY, own_gate, tiles, n, gate, QUERY);
        product(p, "k and v", WIDTH, SMALL, own_k, tiles, n, k, SMALL); product(p, "k and v", WIDTH, SMALL, own_v, tiles, n, v, SMALL);
    }
    p.wait();
    p.step("heads", "long_heads", {q, k, v, l.q_norm, l.k_norm, queries, l.store}, each(n), lanes, Args{QUERY, room, n, 0, 0, c.first, number % 4 == 3 ? 0 : WINDOW});
    p.wait();
    p.step("attention", "long_attention", {queries, l.store, seen}, grid((n + 31)/32, HEADS), MTLSizeMake(128, 1, 1), Args{QUERY, room, n, 0, 0, c.first, number % 4 == 3 ? 0 : WINDOW});
    p.wait();
    p.step("gate's sigmoid", "long_gate", {seen, gate, wide}, each(n), lanes, Args{QUERY, 0, n, 0, 0, 0, 0});
    p.wait();
    if (unit) {
        ready_inputs(p, QUERY, 64, answer, wide, answer_codes, n, false);
        p.wait();
        columns(p, l.out, answer, 64, n, WIDTH, 0, apart[4]);
        p.wait();
        unit_product(p, "attention's output", l.out, answer, 64, answer_codes, own_out, apart[4], WIDTH, n, c.owed, WIDTH);
    } else product(p, "attention's output", QUERY, WIDTH, own_out, wide, n, c.owed, WIDTH);
    p.wait();
}

const float * Long::read(const int32_t * ids, int n, int rows_wanted) {
    const int small = kinds[0].sizes.size() > 1 ? kinds[0].sizes[kinds[0].sizes.size() - 2].N : 0;
    need(n > 0 && n <= room, "number of tokens");
    const auto parts = sizes_of(n, small, int(pieces.size()));
    const int count = int(parts.size()), depth = int(layers.size());
    need(rows_wanted > 0 && rows_wanted <= ROWS && rows_wanted <= parts.back(), "number of rows with scores");
    const int after = count == 1 ? 0 : late >= 0 ? std::min(late, count - 1) : count > 2 ? 2 : 1;
    for (int j = 0, at = 0; j < count; at += parts[size_t(j)], ++j) { pieces[size_t(j)].first = at; pieces[size_t(j)].n = parts[size_t(j)]; }
    if (int(opened.size()) < std::max(1, after)) opened.resize(size_t(std::max(1, after)));
    if (int(closing.size()) < count - after) closing.resize(size_t(count - after));
    const int ups = std::max(1, after), downs = count - after;
    neural_products = 0;
    neural.times.clear(); cores.times.clear();

    const auto began = std::chrono::steady_clock::now();
    Passes p(engine.queue, [this](std::string_view f) { return engine.pipeline(f, 1); }, 8);
    p.trace = trace;
    for (int j = 0; j < count; ++j) {
        const auto & c = pieces[size_t(j)];
        p.step("embed", "long_embed", {{[engine.chip.device newBufferWithBytes:ids + c.first length:size_t(c.n)*4 options:MTLResourceStorageModeShared], 0}, table.data, c.stream}, each(c.n), lanes, Args{WIDTH, 0, c.n, 0, 0, 0, 0});
    }
    p.wait();
    const auto join = [&](const Piece & c, Span post, Span norm, bool first) {
        p.step("join", first ? "long_join_first" : "long_join", {c.stream, c.owed, post, norm, c.stream, tiles}, each(c.n), lanes, Args{WIDTH, 0, c.n, 0, 0, 0, 0});
        p.wait();
    };
    const auto look = [&](int layer, int piece) {
        if (!watch) return;
        p.finish();
        const auto & c = pieces[size_t(piece)];
        watch(layer, piece, (const float *) c.stream.buffer.contents, c.first, c.n);
    };
    // The sums of one unit's rows of the last product, added into what is owed.
    const auto close = [&](int step) {
        const Kind & kind = kinds[1];
        const Slot & s = closing[size_t(step%downs)];
        const Weight & w = layers[size_t(step/count)].feed_down;
        const auto & c = pieces[size_t(step%count)];
        const int end = kind.M - kind.cores;
        take(p, s);
        const auto add = [&](int rows, int from, const Span & apart, const Span & sums) {
            p.step("sums of down", "long_add", {apart, s.large, s.steps, w.scales, sums, c.owed}, grid((c.n + 63)/64, rows/32), lanes, Part{kind.K, rows, c.n, kind.most, 128, from, WIDTH});
        };
        if (s.size->neural) add(s.size->neural, end - s.size->neural, s.sums[0].apart_neural, s.sums[0].neural.at(s.size->N).span);
        if (kind.cores) add(kind.cores, end, s.sums[0].apart_cores, s.sums[0].cores);
        p.wait();
    };
    const auto middle = [&](int step) {
        const int number = step/count;
        const Kind & kind = kinds[0];
        const Layer & l = layers[size_t(number)];
        const auto & c = pieces[size_t(step%count)];
        Slot & s = opened[size_t(step%ups)];
        const int end = kind.M - kind.cores, own = s.size->graphics;
        auto & set = rows[number%2];
        take(p, s);
        if (step%count == 0) ready_rows(p, kinds[1], l.feed_down, set[2]);       // the last layer but one is through with this memory
        const auto add = [&](int rows, int from, const Span & up, const Span & gate, const Span & sums_up, const Span & sums_gate) {
            p.step("SwiGLU", "long_glu_add", {up, gate, s.large, s.steps, l.feed_up.scales, l.feed_gate.scales, sums_up, sums_gate, wide}, grid((c.n + 63)/64, rows/32), lanes,
                Part{kind.K, rows, c.n, kind.most, PART, from, INNER});
        };
        if (s.size->neural) add(s.size->neural, end - s.size->neural, s.sums[0].apart_neural, s.sums[1].apart_neural, s.sums[0].neural.at(s.size->N).span, s.sums[1].neural.at(s.size->N).span);
        if (kind.cores) add(kind.cores, end, s.sums[0].apart_cores, s.sums[1].apart_cores, s.sums[0].cores, s.sums[1].cores);
        if (own) p.step("SwiGLU", "long_glu", {s.sums[0].graphics, s.sums[1].graphics, wide}, each(c.n), lanes, Args{INNER, own, c.n, 0, own, 0, 0});
        p.wait();
        Slot & to = closing[size_t(step%downs)];
        give(p, kinds[1], to, wide, c.n, {{&l.feed_down, &set[2]}});
        if (const int mine = to.size->graphics) {
            if (unit) { p.wait(); unit_product(p, "down", l.feed_down, to, kinds[1].most, to.codes.at(to.size->N).span, set[2].graphics, to.sums[0].apart_graphics, mine, c.n, c.owed, WIDTH); }
            else product(p, "down", INNER, mine, set[2].graphics, wide, c.n, c.owed, WIDTH);
        }
        p.wait();
    };
    const auto open = [&](int step) {
        const int number = step/count;
        const Layer & l = layers[size_t(number)];
        const auto & c = pieces[size_t(step%count)];
        Slot & s = opened[size_t(step%ups)];
        auto & set = rows[number%2];
        if (step%count == 0) { ready_rows(p, kinds[0], l.feed_up, set[0]); ready_rows(p, kinds[0], l.feed_gate, set[1]); }
        give(p, kinds[0], s, tiles, c.n, {{&l.feed_up, &set[0]}, {&l.feed_gate, &set[1]}});
        if (unit) p.wait();
        if (const int own = s.size->graphics) for (int i = 0; i < 2; ++i) {
            auto & to = s.sums[i].graphics;
            if (!to.buffer) to = room_for(size_t(PART)*size_t(kinds[0].graphics)*4);
            if (unit) unit_product(p, "up and gate", i ? l.feed_gate : l.feed_up, s, kinds[0].most, s.codes.at(s.size->N).span, set[i].graphics, s.sums[i].apart_graphics, own, c.n, to, own);
            else product(p, "up and gate", WIDTH, own, set[i].graphics, tiles, c.n, to, own);
        }
        p.wait();
    };
    for (int step = 0; step < (depth + 1)*count; ++step) {
        const int number = step/count, piece = step%count;
        if (after && step >= after && step - after < depth*count) middle(step - after);
        if (number) close(step - count);
        if (number == depth) {          // the prompt's last tokens, or for a test all of them
            if (!watch && piece < count - 1) continue;
            join(pieces[size_t(piece)], layers.back().feed_post, output_norm, false);
            look(number - 1, piece);
            continue;
        }
        const Layer & l = layers[size_t(number)];
        if (!piece) for (const auto & [w, to] : {std::pair{&l.q, own_q}, {&l.k, own_k}, {&l.v, own_v}, {&l.gate, own_gate}, {&l.out, own_out}})
            unpack(p, *w, w->M, to);
        join(pieces[size_t(piece)], number ? layers[size_t(number) - 1].feed_post : Span{}, l.attn_norm, number == 0);
        if (number) look(number - 1, piece);
        attention(p, number, pieces[size_t(piece)]);
        join(pieces[size_t(piece)], l.attn_post, l.feed_norm, false);
        open(step);
        if (!after) middle(step);
    }
    p.step("table", "long_table", {output.data, tiles, scores}, grid(TOKENS/16, rows_wanted), lanes, Args{WIDTH, TOKENS, rows_wanted, pieces[size_t(count) - 1].n - rows_wanted, TOKENS, 0, 0});
    p.finish();
    neural.finish(); cores.finish();
    total = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    if (failed) core::fail("the Neural Engine failed in %d products", int(failed));
    const auto sum = [](const std::vector<core::Lane::Time> & all) { double s = 0; for (const auto & t : all) s += t.to - t.from; return s; };
    chip = sum(p.times); neural_time = sum(neural.times); cores_time = sum(cores.times);
    steps = p.steps;
    return (const float *) scores.buffer.contents;
}

}  // namespace muse
