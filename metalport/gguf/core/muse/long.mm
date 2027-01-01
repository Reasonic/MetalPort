#include "long.h"
#include <chrono>
#include <cmath>
#include <cstring>

namespace muse {
using core::need, core::Passes;

constexpr int STRIPE = 64, PART = 1024, QUERY = HEADS*HEAD, SMALL = SHARED*HEAD;       // tokens of a tile, and of a piece
struct Args { int K, M, N, row, pitch, first, window; float pre = PRE, post = POST; };       // as in long.metal
static int whole(int n) { return (n + STRIPE - 1)/STRIPE*STRIPE; }

// The order "row" of Q4_K: a row's codes, then one (scale, minimum) for each 256 columns. Only for files in which all eight groups of a block have
// the same scale and minimum, as in Muse's.
static void to_rows(const uint8_t * from, uint8_t * to, int K) {
    const int blocks = K/256;
    for (int b = 0; b < blocks; ++b, from += 144) {
        const auto six = [&](int j) { return j < 4 ? from[j] & 63 : (from[j + 4] & 15) | (from[j - 4] >> 6) << 4; };
        const auto low = [&](int j) { return j < 4 ? from[j + 4] & 63 : from[j + 4] >> 4 | (from[j] >> 6) << 4; };
        for (int j = 1; j < 8; ++j) need(six(j) == six(0) && low(j) == low(0), "a block with several scales");
        __fp16 d, least;
        memcpy(&d, from + 12, 2); memcpy(&least, from + 14, 2);
        const __fp16 pair[2] = {__fp16(float(d)*float(six(0))), __fp16(float(least)*float(low(0)))};
        memcpy(to + b*128, from + 16, 128);
        memcpy(to + blocks*128 + b*4, pair, 4);
    }
}

Span Long::room_for(size_t bytes) {      // tracked by Metal, as the submissions of a prompt overlap
    id<MTLBuffer> b = [engine.chip.device newBufferWithLength:(bytes + 16383)/16384*16384 options:MTLResourceStorageModeShared];
    if (!b) core::fail("no memory for %.1f MB", double(bytes)/1e6);
    return {b, 0};
}
Long::Weight Long::load(const std::string & name) {
    const auto it = file.tensors.find(name + ".weight");
    if (it == file.tensors.end() || it->second.type != "Q4_K") core::fail("need %s in Q4_K", name.c_str());
    Weight w{{}, int(it->second.ne[0]), int(it->second.ne[1])};
    const size_t row = size_t(w.K)/256*132, old = size_t(w.K)/256*144;
    w.data = {engine.room(row*size_t(w.M)), 0};
    std::vector<uint8_t> bytes(it->second.bytes);
    file.read(it->second, bytes.data());
    auto * to = (uint8_t *) w.data.buffer.contents; const auto * from = bytes.data(); const int K = w.K, M = w.M;
    dispatch_apply(size_t((M + 255)/256), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t part) {
        for (int m = int(part)*256; m < std::min(M, int(part)*256 + 256); ++m) to_rows(from + size_t(m)*old, to + size_t(m)*row, K);
    });
    return w;
}
Span Long::plain(const std::string & name) {
    const auto it = file.tensors.find(name + ".weight");
    if (it == file.tensors.end() || it->second.type != "F32") core::fail("need %s in F32", name.c_str());
    Span s{engine.room(it->second.bytes), 0};
    file.read(it->second, s.buffer.contents);
    return s;
}

Long::Long(core::Engine & engine, const std::string & path, int count, int room) : engine(engine), file(path), layers(size_t(count)), room(whole(room)) {
    for (const auto & [key, value] : std::map<std::string, double>{{"block_count", LAYERS}, {"embedding_length", WIDTH}, {"feed_forward_length", INNER}, {"attention.head_count", HEADS},
            {"attention.head_count_kv", SHARED}, {"attention.key_length", HEAD}, {"attention.sliding_window", WINDOW}}) {
        const auto it = file.numbers.find("muse-glimmer." + key);
        if (it == file.numbers.end() || it->second != value) core::fail("this engine doesn't fit the model: %s", key.c_str());
    }
    need(count > 0 && count <= LAYERS, "number of layers");
    table = load("token_embd"); output = load("output"); output_norm = plain("output_norm");
    for (int i = 0; i < count; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        layers[size_t(i)] = {load(b + "attn_q"), load(b + "attn_k"), load(b + "attn_v"), load(b + "attn_gate"), load(b + "attn_output"), load(b + "ffn_gate"), load(b + "ffn_up"), load(b + "ffn_down"),
            plain(b + "attn_norm"), plain(b + "post_attention_norm"), plain(b + "attn_q_norm"), plain(b + "attn_k_norm"), plain(b + "ffn_norm"), plain(b + "post_ffw_norm"),
            room_for(size_t(this->room)*HEAD*SHARED*2*2)};
    }
    for (int at = 0; at < this->room; at += PART) pieces.push_back({at, 0, room_for(size_t(PART)*WIDTH*4), room_for(size_t(PART)*WIDTH*4)});
    constexpr size_t N = PART;
    scores = room_for(size_t(ROWS)*TOKENS*4);
    tiles = room_for(N*WIDTH*2); q = room_for(N*QUERY*4); k = room_for(N*SMALL*4); v = room_for(N*SMALL*4); gate = room_for(N*QUERY*4); queries = room_for(N*QUERY*2); seen = room_for(N*QUERY*4);
    up = room_for(N*INNER*4); feed_gate = room_for(N*INNER*4); wide = room_for(N*INNER*2);
    const auto half = [&](size_t K, size_t M) { return room_for(K*M*2); };
    half_q = half(WIDTH, QUERY); half_k = half(WIDTH, SMALL); half_v = half(WIDTH, SMALL); half_gate = half(WIDTH, QUERY); half_out = half(QUERY, WIDTH);
    half_feed_gate = half(WIDTH, INNER); half_up = half(WIDTH, INNER); half_down = half(INNER, WIDTH);
}

void Long::unpack(Passes & p, const Weight & w, Span to, int from, int rows) {
    p.step("unpack", "long_unpack", {w.data, to}, MTLSizeMake(NSUInteger(w.K/256), NSUInteger(rows/8), 1), MTLSizeMake(16, 1, 1), Args{w.K, rows, 0, from, 0, 0, 0});
}
void Long::product(Passes & p, const char * name, const Weight & w, Span half, Span x, int n, Span out) {
    const int stripes = whole(n)/STRIPE;
    for (int s = 0; s < stripes; s += 4)        // 256 tokens with all weights, so that their inputs stay in the cache
        p.step(name, "long_product", {half, x + size_t(s)*STRIPE*size_t(w.K)*2, out + size_t(s)*STRIPE*size_t(w.M)*4}, MTLSizeMake(NSUInteger(std::min(4, stripes - s)), NSUInteger(w.M/32), 1),
            MTLSizeMake(32, 1, 1), Args{w.K, w.M, n, 0, w.M, 0, 0});
}
void Long::weights(Passes & p, const Layer & l) {
    const std::pair<const Weight *, Span> all[] = {{&l.q, half_q}, {&l.k, half_k}, {&l.v, half_v}, {&l.gate, half_gate}, {&l.out, half_out}, {&l.feed_gate, half_feed_gate}, {&l.feed_up, half_up}, {&l.feed_down, half_down}};
    for (const auto & [w, to] : all) unpack(p, *w, to, 0, w->M);
}
static const MTLSize lanes = MTLSizeMake(32, 1, 1);
static MTLSize each(int n) { return MTLSizeMake(NSUInteger(n), 1, 1); }

void Long::layer(Passes & p, int number, Piece & c) {
    const Layer & l = layers[size_t(number)];
    const int n = c.n;
    const auto join = [&](Span post, Span norm, bool first) {
        p.step("join", first ? "long_join_first" : "long_join", {c.stream, c.owed, post, norm, c.stream, tiles}, each(n), lanes, Args{WIDTH, 0, n, 0, 0, 0, 0});
        p.wait();
    };
    join(number ? layers[size_t(number) - 1].feed_post : Span{}, l.attn_norm, number == 0);
    product(p, "q", l.q, half_q, tiles, n, q); product(p, "gate", l.gate, half_gate, tiles, n, gate); product(p, "k and v", l.k, half_k, tiles, n, k); product(p, "k and v", l.v, half_v, tiles, n, v);
    p.wait();
    p.step("heads", "long_heads", {q, k, v, l.q_norm, l.k_norm, queries, l.store}, each(n), lanes, Args{QUERY, room, n, 0, 0, c.first, 0});
    p.wait();
    p.step("attention", "long_attention", {queries, l.store, seen}, MTLSizeMake(NSUInteger(n + 31)/32, HEADS, 1), MTLSizeMake(128, 1, 1), Args{QUERY, room, n, 0, 0, c.first, number % 4 == 3 ? 0 : WINDOW});
    p.wait();
    p.step("gate's sigmoid", "long_gate", {seen, gate, wide}, each(n), lanes, Args{QUERY, 0, n, 0, 0, 0, 0});
    p.wait();
    product(p, "attention's output", l.out, half_out, wide, n, c.owed);
    p.wait();
    join(l.attn_post, l.feed_norm, false);
    product(p, "up", l.feed_up, half_up, tiles, n, up); product(p, "feed gate", l.feed_gate, half_feed_gate, tiles, n, feed_gate);
    p.wait();
    p.step("swiglu", "long_glu", {up, feed_gate, wide}, each(n), lanes, Args{INNER, 0, n, 0, 0, 0, 0});
    p.wait();
    product(p, "down", l.feed_down, half_down, wide, n, c.owed);
    p.wait();
}

const float * Long::read(const int32_t * ids, int n, int rows) {
    need(n > 0 && n <= room && rows > 0 && rows <= ROWS && rows <= (n - 1)%PART + 1, "number of tokens");
    const auto began = std::chrono::steady_clock::now();
    Passes p(engine.queue, [this](std::string_view f) { return engine.pipeline(f); }, 8);
    p.trace = trace;
    int count = 0;
    for (auto & c : pieces) {
        c.n = std::max(0, std::min(PART, n - c.first));
        if (!c.n) continue;
        ++count;
        p.step("embed", "long_embed", {{[engine.chip.device newBufferWithBytes:ids + c.first length:size_t(c.n)*4 options:MTLResourceStorageModeShared], 0}, table.data, c.stream}, each(c.n), lanes, Args{WIDTH, 0, c.n, 0, 0, 0, 0});
    }
    p.wait();
    for (int i = 0; i < int(layers.size()); ++i) {
        weights(p, layers[size_t(i)]);
        p.wait();
        for (int j = 0; j < count; ++j) layer(p, i, pieces[size_t(j)]);
        p.give();
        if (watch) {        // the stream with what is owed, as llama.cpp has it after a layer
            p.finish();
            const auto * post = (const float *) layers[size_t(i)].feed_post.buffer.contents;
            for (int j = 0; j < count; ++j) {
                const auto & c = pieces[size_t(j)];
                std::vector<float> out(size_t(c.n)*WIDTH);
                const auto * s = (const float *) c.stream.buffer.contents, * o = (const float *) c.owed.buffer.contents;
                for (size_t t = 0; t < size_t(c.n); ++t, s += WIDTH, o += WIDTH) {
                    double sum = 0;
                    for (int d = 0; d < WIDTH; ++d) sum += double(o[d])*o[d];
                    const float scale = float(1/std::sqrt(sum/WIDTH + POST));
                    for (size_t d = 0; d < size_t(WIDTH); ++d) out[t*WIDTH + d] = s[d] + o[d]*scale*post[d];
                }
                watch(i, j, out.data(), c.first, c.n);
            }
        }
    }
    auto & c = pieces[size_t(count) - 1];
    p.step("join", "long_join", {c.stream, c.owed, layers.back().feed_post, output_norm, c.stream, tiles}, each(c.n), lanes, Args{WIDTH, 0, c.n, 0, 0, 0, 0});
    p.wait();
    p.step("table", "long_table", {output.data, tiles, scores}, each(TOKENS), lanes, Args{WIDTH, TOKENS, rows, c.n - rows, 0, 0, 0});
    p.finish();
    total = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    chip = 0;
    for (const auto & t : p.times) chip += t.to - t.from;
    steps = p.steps;
    return (const float *) scores.buffer.contents;
}

}  // namespace muse
