#include "long.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>

namespace muse {
using core::need, core::Passes;

constexpr int STRIPE = 64, PART = 1024, QUERY = HEADS*HEAD, SMALL = SHARED*HEAD, WIDE = 32;       // STRIPE: cuts of a prompt move by so many tokens. PART: most tokens of a piece. WIDE: SIMD groups that share a copy of the keys
struct Args { int K, M, N, row, pitch, first, window; float pre = PRE, post = POST; };       // as in long.metal
struct Part { int K, M, N, most, group, row, pitch; };
struct Unit { int K, M, N, most, group, row, pitch, halves, first; };     // as in long_unit.metal
static const MTLSize lanes = MTLSizeMake(32, 1, 1);
static MTLSize each(int n) { return MTLSizeMake(NSUInteger(n), 1, 1); }
static MTLSize grid(int a, int b) { return MTLSizeMake(NSUInteger(a), NSUInteger(b), 1); }

static const char * const LARGE[] = {"attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
static bool known(const core::Tensor & t) { return t.type == "Q4_K" && (t.order == "q4.tiles16" || t.order == "q4.rows32"); }
bool Long::fits(const muse::Layer & layer, const muse::Layer & end) {
    return known(end["output"]) && std::all_of(std::begin(LARGE), std::end(LARGE), [&](const char * name) { return known(layer[name]); });
}
// A weight as it is loaded, and each row's scale in INT8, in which its largest weight is 127.
Long::Weight Long::weight(const core::Tensor & t) {
    need(known(t), "a large weight is in an order that long prompts can't read");
    Weight w{t.data, room_for(size_t(t.ne[1])*4), int(t.ne[0]), int(t.ne[1]), t.order == "q4.rows32"};
    auto * scales = (float *) w.scales.buffer.contents;
    const size_t blocks = size_t(w.K)/256, side = w.rows32 ? 32 : 16;
    const auto * from = (const uint8_t *) t.data.buffer.contents + t.data.at;
    const bool rows32 = w.rows32;
    const uint8_t * pairs = rows32 ? from + 4096 : from + blocks*size_t(w.M)/16*2048;
    const size_t pitch = rows32 ? 4224 : 64;
    dispatch_apply(size_t(w.M)/side, DISPATCH_APPLY_AUTO, ^(size_t m) {
        float top[32] = {};
        for (size_t b = 0; b < blocks; ++b) {
            const auto * p = (const __fp16 *) (pairs + (m*blocks + b)*pitch);
            for (size_t r = 0; r < side; ++r) {
                const float scale = p[2*r], least = 7.5f*scale - float(p[2*r + 1]);
                top[r] = std::max({top[r], std::abs(least), std::abs(15*scale - least)});
            }
        }
        for (size_t r = 0; r < side; ++r) scales[m*side + r] = std::max(top[r], 1e-30f)/127;
    });
    return w;
}

static std::vector<int> sizes_of(int n, int small, int least) {        // pieces of a prompt. small: tokens of the next smaller model, which saves time at the end of a prompt. least: fewest of the last piece
    std::vector<int> all;
    const int rest = n%PART;
    if (small && n > small && (n <= 2*small || (rest >= 128 && rest <= 2*small - PART))) {
        for (; n > 2*small; n -= PART) all.push_back(PART);
        all.push_back((n/2 + 63)/64*64);
        all.push_back(n - all.back());
    } else for (; n > 0; n -= PART) all.push_back(std::min(n, PART));
    if (all.size() > 1 && all.back() < least) { all[all.size() - 2] -= STRIPE; all.back() += STRIPE; }
    return all;
}

Long::Long(core::Engine & engine, const muse::Layer & start, const muse::Layer * from, int count, const muse::Layer & end, const Split & split)
    : engine(engine), late(split.late), unit(engine.chip.unit), neural(engine.chip.device), cores(engine.chip.device) {
    if (const char * t = getenv("CORE_LONG_M5")) { int a = 1, w = 0, h = 1; need(sscanf(t, "%d,%d,%d", &a, &w, &h) == 3, "CORE_LONG_M5"); m5 = {a != 0, w != 0, h != 0}; }
    need(count > 0 && count <= LAYERS && start["token_embd"].type == "Q4_K" && start["token_embd"].order == "file", "the layers of long prompts");
    table = start["token_embd"].data; output = weight(end["output"]); output_norm = end["output_norm"].data;
    for (int i = 0; i < count; ++i) {
        const auto & l = from[i];
        layers.push_back({weight(l["attn_q"]), weight(l["attn_k"]), weight(l["attn_v"]), weight(l["attn_gate"]), weight(l["attn_output"]), weight(l["ffn_gate"]), weight(l["ffn_up"]), weight(l["ffn_down"]),
            l["attn_norm"].data, l["post_attention_norm"].data, l["attn_q_norm"].data, l["attn_k_norm"].data, l["ffn_norm"].data, l["post_ffw_norm"].data, l.window});
    }
    constexpr size_t N = PART;
    scores = room_for(size_t(ROWS)*TOKENS*4);
    text = room_for(N*WIDTH*2); factor = room_for(N*4); text_sizes = room_for(N*4); sums = room_for(N*(WIDTH/256)*4);
    q = room_for(N*QUERY*2); k = room_for(N*SMALL*2); v = room_for(N*SMALL*2); gate = room_for(N*QUERY*2); seen = room_for(N*QUERY*2); ends = room_for(N*HEADS*4);
    mid = room_for(N*QUERY*2); mid_factor = room_for(N*4); mid_sums = room_for(N*(QUERY/256)*4);

    kinds[0].K = WIDTH; kinds[0].M = INNER; kinds[0].most = 64;
    kinds[1].K = INNER; kinds[1].M = WIDTH; kinds[1].most = 128;
    for (int i = 0; i < 2; ++i) {
        kinds[i].cores = core::cores_ready() ? (i ? split.down : split.up) : 0;
        need(kinds[i].cores >= 0 && kinds[i].cores <= kinds[i].M && kinds[i].cores%32 == 0, "rows of the processor");
    }
    build();
    loader = std::thread([this, folder = split.models] {
        @autoreleasepool {
            try { load(folder); }
            catch (const std::exception & x) { broken = std::current_exception(); fprintf(stderr, "long prompts are read by the GPU alone: %s\n", x.what()); }
        }
        done = true;
    });
}
Long::~Long() { if (loader.joinable()) loader.join(); }
void Long::settle() {
    if (loader.joinable()) loader.join();
    if (broken) std::rethrow_exception(broken);
}

// The models of the Neural Engine. After an update of macOS, or in a program with a new name, the system prepares them anew: about 25 s (M4 Max). So this runs in the background.
void Long::load(const std::string & folder) {
    // Who has which rows: the GPU the first ones, then the Neural Engine, then the processor.
    for (int i = 0; i < 2; ++i) {
        auto & kind = kinds[i];
        if (!folder.empty()) for (const char * size : {"-128", "-256", "-384", "-512", "-small", ""}) {
            Size s;
            if (!s.model.load(folder + "/" + std::to_string(kind.K) + "x" + std::to_string(kind.M) + size + ".mlmodelc")) continue;
            s.N = s.model.N; s.neural = s.model.M; s.graphics = kind.M - kind.cores - s.neural;
            need(s.model.K == kind.K && s.graphics >= 0 && s.graphics%(unit ? 64 : 32) == 0 && s.neural%32 == 0 && (!kind.whole || kind.whole == s.model.whole), "the Neural Engine's models");
            kind.whole = s.model.whole; kind.widest = std::max(kind.widest, s.neural); kind.graphics = std::max(kind.graphics, s.graphics);
            kind.sizes.push_back(s);
        }
        need(folder.empty() || (!kind.sizes.empty() && kind.sizes.back().N == PART), "no models for the Neural Engine in this folder");
        if (kind.sizes.empty()) { Size s; s.N = PART; s.graphics = kind.graphics = kind.M - kind.cores; kind.sizes.push_back(s); }
    }
    if (const Size & small = kinds[0].sizes.front(); small.neural) {
        wake_codes = core::Shared::make(engine.chip.device, small.N, kinds[0].K, true); wake_sums = core::Shared::make(engine.chip.device, small.N, small.neural, false);
        need(wake_codes && wake_sums, "shared memory");
    }
    for (auto & set : rows) for (int i = 0; i < 3; ++i) {
        const auto & kind = kinds[i/2];
        if (kind.whole) { set[i].lines = core::Shared::make(engine.chip.device, kind.whole, kind.K, true); need(bool(set[i].lines), "shared memory"); }
        if (kind.cores) set[i].panels = room_for(size_t(kind.cores)*size_t(kind.K));
    }
}

void Long::wake() {
    if (!works()) return;
    const Size & small = kinds[0].sizes.front();
    if (small.neural) neural.add(neural.count, 0, "wake", [&small, this] { small.model.run(wake_codes, rows[0][0].lines, wake_sums); });        // what comes out is for nobody
    if (kinds[0].cores) cores.add(cores.count, 0, "wake", [] {
        static const std::vector<int8_t> x(256*32, 1), w(256*32, 1);
        std::vector<__fp16> y(32*32);
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
        while (std::chrono::steady_clock::now() < until) core::cores_product(256, 32, 32, x.data(), w.data(), y.data());
    });
}

// Its kernels, in the background. Otherwise the first long prompt would make them one after the other.
void Long::build() {
    std::vector<std::string> all = {"long_embed", "long_taken", "long_join", "long_join_first", "mu_prompt_store", "mu_prompt_attend_copy", "mu_prompt_gate_sums", "long_sizes", "long_peaks", "long_widest", "long_pick", "long_add", "long_glu_add", "round_blank"};
    const bool rows32 = output.rows32, panels = kinds[0].cores || kinds[1].cores;
    for (const char * name : {"long_table", "long_rows", "long_apart"}) all.push_back(std::string(name) + (rows32 ? "_32" : ""));
    if (panels) { all.push_back(rows32 ? "long_rows_panels_32" : "long_rows_panels"); all.push_back("long_codes_panels"); }
    if (unit || !kinds[0].cores || !kinds[1].cores) all.push_back("long_codes");
    if (unit) {
        all.push_back("mu_unit_prompt_attend");
        all.push_back(m5.halves ? "long_glu_half" : "long_glu");
        for (const int some : {64, 128, 192, 256}) for (const char * lists : {"", "_lists"}) all.push_back("long_open_" + std::to_string(some) + lists);
    } else {
        all.push_back("long_shares");
        for (const int some : {8, 16, 24, 32}) {
            for (const char * name : {"mu_prompt_query_", "mu_prompt_output_"}) all.push_back(name + std::to_string(some/8));
            for (const char * name : {"muse_feed_open_", "muse_feed_down_"}) all.push_back(name + std::to_string(some));
        }
    }
    std::vector<core::Engine::Need> list;
    for (const auto & name : all) list.push_back({name, 1});
    engine.prepare(list);
}

// As for short prompts: whole tiles of 32 tokens, then one of 8 to 32 for the rest. f(tokens of a tile, first token, tiles)
template<class F> static void in_tiles(int n, F f) {
    if (n >= 32) f(32, 0, n/32);
    if (n%32) f((n%32 + 7)/8*8, n/32*32, 1);
}
static const MTLSize eight = MTLSizeMake(256, 1, 1);
void Long::product(Passes & p, const char * name, const char * kernel, const Weight & w, Span x, Span factor, Span sums, int n, Span out, int bytes) {
    const struct { int outputs, to; } size = {w.M, w.M};
    in_tiles(n, [&](int some, int first, int tiles) {
        const size_t r = size_t(first);
        p.step(name, (kernel + std::to_string(some/8)).c_str(), {w.data, x + r*size_t(w.K)*2, factor + r*4, sums + r*size_t(w.K/256)*4, out + r*size_t(w.M*bytes)}, grid(w.M/16, tiles), eight, size);
    });
}
int Long::group(int K) const { return K <= 8192 && !narrow ? PART : 128; }
void Long::ready_inputs(Passes & p, int K, int most, Inputs & s, Span x, Span codes, int n, bool panels, Span sizes) {
    const int some = group(K), lists = (n + some - 1)/some;         // one list of large columns for so many tokens
    const bool one = some == PART;
    const Part a{K, 0, n, most, some, 0, 0};
    const size_t k = size_t(K), N = PART;
    const auto once = [&](Span & to, size_t bytes) { if (!to.buffer) to = room_for(bytes); };
    once(s.sizes, N*4); once(s.classes, 8*k*2); once(s.bits, 8*k/8); once(s.list, size_t(8*most)*4); once(s.large, N*size_t(most)*2); once(s.steps, N*8);
    if (panels) once(s.panels, N*k);
    if (!sizes.buffer) {        // a join leaves them with the text
        sizes = s.sizes;
        p.step("inputs: sizes", "long_sizes", {x, sizes}, each(n), lanes, a);
        p.wait();
    }
    p.step("inputs: peaks", "long_peaks", {x, sizes, s.classes}, grid(K/256, (n + 127)/128), lanes, a);
    p.wait();
    if (one) { p.step("inputs: widest", "long_widest", {s.classes}, each(K/256), MTLSizeMake(64, 1, 1), a); p.wait(); }
    p.step("inputs: pick", "long_pick", {s.classes, s.bits, s.list}, each(lists), lanes, a);
    p.wait();
    p.step("inputs: codes", panels ? "long_codes_panels" : "long_codes", {x, s.bits, s.list, codes, s.large, s.steps, s.panels}, each(n), lanes, a);
}
void Long::columns(Passes & p, const Weight & w, const Inputs & in, int most, int n, int rows, int from, Span & apart, const char * whose) {
    const int some = group(w.K);
    if (!apart.buffer) apart = room_for(size_t(PART/some*w.M*most)*2);
    p.step(whose, w.rows32 ? "long_apart_32" : "long_apart", {w.data, in.list, w.scales, apart}, each(rows), lanes, Part{w.K, rows, n, most, some, from, w.M});
}
// The GPU's own rows with its matrix unit: whole tiles of 256 tokens, then one of 64 to 256 for the rest.
void Long::unit_product(Passes & p, const char * name, const Weight & w, const Inputs & in, int most, Span codes, int rows, int n, Span out, int pitch, bool halves) {
    const bool lists = group(w.K) < PART;
    need(!lists || w.K > 8192, "no kernel of the matrix unit picks these columns for 128 tokens");
    const auto tiles = [&](int some, int first, int count) {
        p.step(name, ("long_open_" + std::to_string(some) + (lists ? "_lists" : "")).c_str(), {w.data, codes, in.list, in.large, in.steps, w.scales, out}, grid(count, rows/32), MTLSizeMake(128, 1, 1),
            Unit{w.K, rows, n, most, lists ? 128 : PART, 0, pitch, halves, first});
    };
    if (n >= 256) tiles(256, 0, n/256);
    if (n%256) tiles((n%256 + 63)/64*64, n/256*256, 1);
}

// A layer's weights of one product, for the units that share it.
void Long::ready_rows(Passes & p, const Kind & kind, const Weight & w, Rows & to) {
    const int end = kind.M - kind.cores;
    if (kind.whole) p.step("weights, INT8", w.rows32 ? "long_rows_32" : "long_rows", {w.data, w.scales, to.lines.span + size_t(kind.whole - kind.widest)*size_t(kind.K)}, grid(kind.K/256, kind.widest/16), lanes, Part{kind.K, kind.widest, 0, 0, 0, end - kind.widest, kind.M});
    if (kind.cores) p.step("weights, INT8", w.rows32 ? "long_rows_panels_32" : "long_rows_panels", {w.data, w.scales, to.panels}, grid(kind.K/256, kind.cores/16), lanes, Part{kind.K, kind.cores, 0, 0, 0, end, kind.M});
}

// The same by the processor, which has nothing else to do beside a GPU with a matrix unit, while the other units work on the layer before.
void Long::prepare(const Kind & kind, const Weight & w, Rows & to, const char * name) {
    const auto * from = (const uint8_t *) w.data.buffer.contents + w.data.at;
    const auto * scales = (const float *) w.scales.buffer.contents;
    auto * lines = (int8_t *) to.lines.base + size_t(kind.whole - kind.widest)*size_t(kind.K);
    const int K = kind.K, rows = kind.widest, first = kind.M - rows;
    to.ready = cores.add(neural.count, to.last, name, [=] { core::rows32_int8(from, K, first, rows, scales, lines); });
}

// Gives products with the same inputs to all units. The GPU's own rows follow behind the cut.
void Long::give(Passes & p, Kind & kind, Slot & s, Span x, int n, int piece, std::initializer_list<std::pair<const Weight *, Rows *>> products) {
    s.n = n; s.size = nullptr; s.neural = s.cores = 0;
    // With several pieces under way the Neural Engine has time for its widest models: for 512 tokens the one for 640 takes longer, but spares the GPU 3,840 rows.
    // Of two pieces the GPU waits for the last product, so there it takes rows of that.
    const bool wide = under_way > (&kind == &kinds[1] && !(unit && m5.wide) ? 2 : 1);
    for (const auto & size : kind.sizes) if (size.N >= n && !s.size && (!wide || size.neural == kind.widest)) s.size = &size;
    const Size & size = *s.size;
    const int K = kind.K, all = (n + by - 1)/by*by;      // all: tokens as the processor takes them
    const size_t N = PART;
    const bool shared = size.neural || kind.cores || unit;
    const auto once = [&](Span & to, size_t bytes) { if (!to.buffer) to = room_for(bytes); };
    if (shared) {
        auto & codes = s.codes[size.N];
        if (!codes) { codes = core::Shared::make(engine.chip.device, size.N, K, true); need(bool(codes), "shared memory"); }
        ready_inputs(p, K, kind.most, s, x, codes.span, n, kind.cores > 0, &kind == &kinds[0] ? text_sizes : Span{});
        const uint64_t ready = p.give();
        int i = 0;
        for (const auto & product : products) {
            const std::string job = (&kind == &kinds[1] ? "down " : i ? "gate " : "up ") + std::to_string(piece);
            auto & sums = s.sums[i++];
            Rows * w = product.second;
            if (size.neural) {
                auto & y = sums.neural[size.N];
                if (!y) { y = core::Shared::make(engine.chip.device, size.N, size.neural, false); need(bool(y), "shared memory"); }
                s.neural = neural.add(p.count, ready, job, [this, &size, &codes, w, &y, n] {
                    // Seen once, in about 10,000 products: "Program Inference error", and the same product worked before and after. Nobody reads the result before the
                    // job ends, so try again. If that fails too, this prompt is given up, as if nobody wanted it any more, and the GPU reads it.
                    if (failed) return;
                    const int product = neural_products++;
                    const auto run = [&](int attempt) { return !(spoil && spoil(product, attempt, y)) && !(!product && core::fault("product")) && size.model.run(codes, w->lines, y); };
                    if (run(0)) return;
                    ++repeated;
                    if (run(1)) return;
                    if (!again) { failed = true; return; }
                    ++replaced;
                    const size_t K = size_t(size.model.K);
                    core::plain_product(size.model.K, size.neural, n, (const int8_t *) codes.base, (const int8_t *) w->lines.base + size_t(size.model.whole - size.neural)*K, (__fp16 *) y.base);
                }, w->ready ? cores.count : nil, w->ready);
                w->last = s.neural;
            }
            if (kind.cores) {
                once(sums.cores, N*size_t(kind.cores)*2);
                const auto * from = (const int8_t *) s.panels.buffer.contents, * rows = (const int8_t *) w->panels.buffer.contents;
                auto * to = (__fp16 *) sums.cores.buffer.contents;
                const int count = kind.cores;
                s.cores = cores.add(p.count, ready, job, [=] { core::cores_product(K, count, all, from, rows, to); });
            }
        }
    }
    if (!shared) p.wait();
    int i = 0;
    for (const auto & product : products) {
        auto & sums = s.sums[i++];
        const Weight & w = *product.first;
        const int end = kind.M - kind.cores;
        if (size.neural) columns(p, w, s, kind.most, n, size.neural, end - size.neural, sums.apart_neural, &kind == &kinds[1] ? "large columns, down, Neural Engine" : "large columns, up and gate, Neural Engine");
        if (kind.cores) columns(p, w, s, kind.most, n, kind.cores, end, sums.apart_cores);
    }
}
void Long::take(Passes & p, const Slot & s) {
    if (s.neural) p.take(neural, s.neural, "Neural Engine");
    if (s.cores) p.take(cores, s.cores, "processor");
}

void Long::show(Passes & p, const char * name, int layer, Span values, size_t count, bool half) {
    if (!peek) return;
    p.finish(); neural.finish(); cores.finish();
    peek(name, layer, (const char *) values.buffer.contents + values.at, count, half);
}

int Long::batch() const { return look_rows > 0 ? std::min(look_rows, PART) : PART; }
void Long::attention(Passes & p, int number, Piece & c, const Keep & keep, bool stored_only) {
    const Parts & l = layers[size_t(number)];
    const int n = c.n;
    if (unit) {
        if (!look_codes.buffer) { look_codes = room_for(size_t(PART)*WIDTH); answer_codes = room_for(size_t(PART)*QUERY); }
        ready_inputs(p, WIDTH, 64, look, text, look_codes, n, false, text_sizes);
        p.wait();
        const std::tuple<const Weight *, Span, const char *> all[] = {{&l.q, q, "q and gate"}, {&l.gate, gate, "q and gate"}, {&l.k, k, "k and v"}, {&l.v, v, "k and v"}};
        for (const auto & [w, out, name] : all) if (!stored_only || w->M == SMALL) unit_product(p, name, *w, look, 64, look_codes, w->M, n, out, w->M, true);
    } else {
        product(p, "k and v", "mu_prompt_query_", l.k, text, factor, sums, n, k, 2); product(p, "k and v", "mu_prompt_query_", l.v, text, factor, sums, n, v, 2);
        if (!stored_only) { product(p, "q and gate", "mu_prompt_query_", l.q, text, factor, sums, n, q, 2); product(p, "q and gate", "mu_prompt_query_", l.gate, text, factor, sums, n, gate, 2); }
    }
    p.wait();
    const size_t rows = size_t(n);
    show(p, "attention's input", number, text, size_t(n)*WIDTH, true);
    show(p, "q", number, q, rows*QUERY, true); show(p, "k", number, k, rows*SMALL, true); show(p, "v", number, v, rows*SMALL, true); show(p, "gate", number, gate, rows*QUERY, true);
    const struct { int at, window; } share = {int(keep.at/2), l.window ? WINDOW : 0};
    p.step("store", "mu_prompt_store", {k, v, l.k_norm, keep.table}, grid(n, SHARED), lanes, share);
    p.wait();
    if (stored_only) return;
    // 16 questions of a token go to one head of keys. attention_unit.metal: one SIMD group has them. attention.metal: two, and WIDE of these share a copy of the keys
    // With the matrix unit few tokens look at once, so that they go over the same keys together and these come from the chip's cache: each such batch is a piece for itself behind all before it
    if (unit_looks) {
        const int some = batch();
        const Span whole = p.check;
        for (int at = 0; at < n; at += some) {
            const size_t from = size_t(at);
            if (at) p.wait();
            p.check = looks_checks + (size_t(c.at)*PART + from)*sizeof(core::Check);
            p.step("attention", "mu_unit_prompt_attend", {q + from*QUERY*2, l.q_norm, checks, keep.table, seen + from*QUERY*2, ends + from*HEADS*4}, MTLSizeMake(1, SHARED, NSUInteger(std::min(some, n - at))), lanes, share);
        }
        p.check = whole;
    }
    else {
        const int groups = std::min(WIDE, 2*n);
        p.step("attention", "mu_prompt_attend_copy", {q, l.q_norm, checks, keep.table, seen, ends}, MTLSizeMake(1, SHARED, NSUInteger((2*n + groups - 1)/groups)), MTLSizeMake(NSUInteger(32*groups), 1, 1), share);
    }
    p.wait();
    show(p, "attention", number, seen, rows*QUERY, true);
    p.step("gate's sigmoid", "mu_prompt_gate_sums", {seen, ends, gate, mid, mid_factor, mid_sums}, grid(n, HEADS/2), MTLSizeMake(64, 1, 1), 1);
    p.wait();
    if (unit) {
        ready_inputs(p, QUERY, 64, answer, mid, answer_codes, n, false);
        p.wait();
        unit_product(p, "attention's output", l.out, answer, 64, answer_codes, WIDTH, n, c.owed, WIDTH);
    } else product(p, "attention's output", "mu_prompt_output_", l.out, mid, mid_factor, mid_sums, n, c.owed, 4);
    p.wait();
    show(p, "attention's output", number, c.owed, rows*WIDTH, false);
}

const float * Long::read(const Store & store, const int32_t * ids, int n, int rows_wanted) {
    settle();
    const int small = kinds[0].sizes.size() > 1 ? kinds[0].sizes[kinds[0].sizes.size() - 2].N : 0;
    need(n > 0, "number of tokens");
    const bool cut = std::accumulate(cuts.begin(), cuts.end(), 0) == n;
    const auto parts = cut ? cuts : sizes_of(n, small, rows_wanted);
    while (pieces.size() < parts.size()) pieces.push_back({0, 0, room_for(size_t(PART)*WIDTH*4), room_for(size_t(PART)*WIDTH*4)});
    if (!checks.buffer || checks.buffer.length < parts.size()*sizeof(core::Check)) checks = room_for(parts.size()*sizeof(core::Check));
    unit_looks = unit && !by_hand && store.stored + n >= look_from;
    if (unit_looks && (!looks_checks.buffer || looks_checks.buffer.length < parts.size()*PART*sizeof(core::Check))) looks_checks = room_for(parts.size()*PART*sizeof(core::Check));
    const int count = int(parts.size()), depth = int(layers.size());
    need(rows_wanted > 0 && rows_wanted <= ROWS && rows_wanted <= parts.back(), "number of rows with scores");
    const int after = count == 1 ? 0 : late >= 0 ? std::min(late, count - 1) : count > 2 ? 2 : 1;
    for (int j = 0, at = 0; j < count; at += parts[size_t(j)], ++j) {
        pieces[size_t(j)].first = at; pieces[size_t(j)].n = parts[size_t(j)];
        auto & c = ((core::Check *) checks.buffer.contents)[j];
        c = {}; c.rows = uint32_t(parts[size_t(j)]); c.stored = c.first = uint32_t(store.stored + at);
        pieces[size_t(j)].at = j;
        if (unit_looks) for (int i = 0; i < int(c.rows); i += batch()) {        // here, before the first step is sent, as every layer reads them
            auto & b = ((core::Check *) looks_checks.buffer.contents)[j*PART + i];
            b = {}; b.rows = uint32_t(std::min(batch(), int(c.rows) - i)); b.stored = b.first = c.stored + uint32_t(i);
        }
    }
    // Products under way at once. A step gives a last product before it closes an older one, so those need one place more.
    under_way = after ? count : 1;
    // Of two pieces one is in attention while the Neural Engine has up and gate of the other: what follows those comes behind the attention.
    const bool behind = after == 1 && count == 2;
    const int ups = std::max(1, after), downs = count - after + (after ? 1 : 0);
    if (int(opened.size()) < ups) opened.resize(size_t(ups));
    if (int(closing.size()) < downs) closing.resize(size_t(downs));
    engine.ready->touch();
    neural_products = repeated = replaced = 0;
    failed = false; rest.end();
    neural.forget(); cores.forget();

    const auto began = std::chrono::steady_clock::now();
    Passes p(engine.queue, engine.fence, [this](std::string_view f) { return engine.pipeline(f, 1); }, 8);
    p.trace = trace; p.held = store.blocks;
    const auto ended = [&](bool whole) -> const float * {
        p.finish(); neural.finish(); cores.finish();
        if (failed) { rest.begin(); fprintf(stderr, "the Neural Engine failed twice at a product of a prompt. The GPU reads this prompt again, and all others alone for the next ten minutes\n"); }
        return whole && !failed ? (const float *) scores.buffer.contents : nullptr;
    };
    for (int j = 0; j < count && !core::fault("blank"); ++j) {        // behind each piece, before anybody writes there
        p.check = checks + size_t(j)*sizeof(core::Check);
        for (const auto & z : blanks) p.step("zeros", "round_blank", {store.keep(z.layer).table}, MTLSizeMake(size_t(z.stretches), size_t(z.layers), 1), lanes, z.how);
    }
    p.check = {};
    for (int j = 0; j < count; ++j) {
        const auto & c = pieces[size_t(j)];
        p.step("embed", "long_embed", {{[engine.chip.device newBufferWithBytes:ids + c.first length:size_t(c.n)*4 options:MTLResourceStorageModeShared], 0}, table, c.stream}, each(c.n), lanes, Args{WIDTH, 0, c.n, 0, 0, 0, 0});
    }
    p.wait();
    const auto join = [&](const Piece & c, Span post, Span norm, bool first) {
        p.step("join", first ? "long_join_first" : "long_join", {c.stream, c.owed, post, norm, c.stream, text, factor, sums, text_sizes}, each(c.n), lanes, Args{WIDTH, 0, c.n, 0, 0, 0, 0});
        p.wait();
    };
    const auto look = [&](int layer, int piece) {
        if (!watch) return;
        p.finish();
        const auto & c = pieces[size_t(piece)];
        watch(layer, piece, (const float *) c.stream.buffer.contents, c.first, c.n);
    };
    const auto mark = [&](int step) { if (trace_pieces) p.part = std::to_string(step%count) + (layers[size_t(std::min(step/count, depth - 1))].window ? " w|" : " a|"); };
    // Of the last layer only the last piece goes on to scores. The others leave their keys and values there, and nobody reads the rest.
    const bool all_needed = all_last || watch || peek || !asked.empty();
    const auto spare = [&](int step) { return !all_needed && step/count == depth - 1 && step%count < count - 1; };
    const auto ahead = [&](const Kind & kind) { return unit && m5.ahead && kind.whole && !kind.cores; };
    for (auto & set : rows) for (auto & one : set) one.last = one.ready = 0;
    if (ahead(kinds[0])) { prepare(kinds[0], layers[0].feed_up, rows[0][0], "weights of up"); prepare(kinds[0], layers[0].feed_gate, rows[0][1], "weights of gate"); }
    if (ahead(kinds[1])) prepare(kinds[1], layers[0].feed_down, rows[0][2], "weights of down");
    // The sums of one unit's rows of the last product, added into what is owed.
    const auto close = [&](int step) {
        if (spare(step)) return;
        mark(step);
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
        show(p, "feed-forward", step/count, c.owed, size_t(c.n)*WIDTH, false);
    };
    const auto middle = [&](int step) {
        mark(step);
        const int number = step/count;
        const Kind & kind = kinds[0];
        const Parts & l = layers[size_t(number)];
        const auto & c = pieces[size_t(step%count)];
        Slot & s = opened[size_t(step%ups)];
        const int end = kind.M - kind.cores, own = s.size->graphics;
        auto & set = rows[number%2];
        if (!spare(step)) take(p, s);
        if (step%count == 0) {          // the last layer but one is through with this memory
            if (!ahead(kinds[1])) ready_rows(p, kinds[1], l.feed_down, set[2]);
            else if (number + 1 < depth) prepare(kinds[1], layers[size_t(number) + 1].feed_down, rows[(number + 1)%2][2], "weights of down");
        }
        if (spare(step)) return;
        const auto add = [&](int rows, int from, const Span & up, const Span & gate, const Span & sums_up, const Span & sums_gate) {
            p.step("SwiGLU", "long_glu_add", {up, gate, s.large, s.steps, l.feed_up.scales, l.feed_gate.scales, sums_up, sums_gate, s.wide}, grid((c.n + 63)/64, rows/32), lanes,
                Part{kind.K, rows, c.n, kind.most, group(kind.K), from, INNER});
        };
        if (s.size->neural) add(s.size->neural, end - s.size->neural, s.sums[0].apart_neural, s.sums[1].apart_neural, s.sums[0].neural.at(s.size->N).span, s.sums[1].neural.at(s.size->N).span);
        if (kind.cores) add(kind.cores, end, s.sums[0].apart_cores, s.sums[1].apart_cores, s.sums[0].cores, s.sums[1].cores);
        if (own && unit) p.step("SwiGLU, own rows", m5.halves ? "long_glu_half" : "long_glu", {s.sums[0].graphics, s.sums[1].graphics, s.wide}, each(c.n), lanes, Args{INNER, own, c.n, 0, own, 0, 0});
        p.wait();
        if (own && unit) { show(p, "up", number, s.sums[0].graphics, size_t(c.n)*size_t(own), m5.halves); show(p, "gate of up", number, s.sums[1].graphics, size_t(c.n)*size_t(own), m5.halves); }
        show(p, "SwiGLU", number, s.wide, size_t(c.n)*INNER, true);
        Slot & to = closing[size_t(step%downs)];
        give(p, kinds[1], to, s.wide, c.n, step%count, {{&l.feed_down, &set[2]}});
        if (const int mine = to.size->graphics) {
            if (unit) { unit_product(p, "down", l.feed_down, to, kinds[1].most, to.codes.at(to.size->N).span, mine, c.n, c.owed, WIDTH); }
            else {
                if (own < INNER) { p.step("sums of SwiGLU", "long_shares", {s.wide, s.shares}, each(c.n), lanes, Args{INNER, 0, c.n, own, 0, 0, 0}); p.wait(); }
                in_tiles(c.n, [&](int some, int first, int tiles) {
                    const size_t r = size_t(first);
                    p.step("down", ("muse_feed_down_" + std::to_string(some)).c_str(), {l.feed_down.data, s.wide + r*INNER*2, s.shares + r*(INNER/16)*4, c.owed + r*WIDTH*4}, grid(mine/16, tiles), eight, 0);
                });
            }
        }
        p.wait();
    };
    const auto open = [&](int step) {
        mark(step);
        const int number = step/count;
        const Parts & l = layers[size_t(number)];
        const auto & c = pieces[size_t(step%count)];
        Slot & s = opened[size_t(step%ups)];
        auto & set = rows[number%2];
        if (!s.wide.buffer) { s.wide = room_for(size_t(PART)*INNER*2); s.shares = room_for(size_t(PART)*(INNER/16)*4); }
        if (step%count == 0) {
            if (!ahead(kinds[0])) { ready_rows(p, kinds[0], l.feed_up, set[0]); ready_rows(p, kinds[0], l.feed_gate, set[1]); }
            else if (number + 1 < depth) {
                auto & next = rows[(number + 1)%2];
                prepare(kinds[0], layers[size_t(number) + 1].feed_up, next[0], "weights of up"); prepare(kinds[0], layers[size_t(number) + 1].feed_gate, next[1], "weights of gate");
            }
        }
        if (spare(step)) return;
        give(p, kinds[0], s, text, c.n, step%count, {{&l.feed_up, &set[0]}, {&l.feed_gate, &set[1]}});
        const int own = s.size->graphics;
        if (own && unit) {
            for (int i = 0; i < 2; ++i) {
                auto & to = s.sums[i].graphics;
                if (!to.buffer) to = room_for(size_t(PART)*size_t(kinds[0].graphics)*4);
                unit_product(p, "up and gate", i ? l.feed_gate : l.feed_up, s, kinds[0].most, s.codes.at(s.size->N).span, own, c.n, to, own, m5.halves);
            }
        } else if (own) in_tiles(c.n, [&](int some, int first, int tiles) {         // these rows are through with SwiGLU here
            const size_t r = size_t(first);
            p.step("up and gate", ("muse_feed_open_" + std::to_string(some)).c_str(), {l.feed_gate.data, l.feed_up.data, text + r*WIDTH*2, factor + r*4, sums + r*(WIDTH/256)*4, s.wide + r*INNER*2, s.shares + r*(INNER/16)*4},
                grid(own/16, tiles), eight, 0);
        });
        p.wait();
    };
    for (int step = 0; step < (depth + 1)*count; ++step) {
        const int number = step/count, piece = step%count;
        if (failed || (store.stop && store.stop())) return ended(false);
        const bool due = after && step >= after && step - after < depth*count;
        if (due && (!behind || number == depth)) middle(step - after);
        if (number) close(step - count);
        mark(step);
        if (number == depth) {          // the prompt's last tokens, or for a test all of them
            if (!watch && asked.empty() && piece < count - 1) continue;
            join(pieces[size_t(piece)], layers.back().feed_post, output_norm, false);
            look(number - 1, piece);
            for (size_t i = 0; i < asked.size(); ++i) {
                const auto & c = pieces[size_t(piece)];
                if (!answers.buffer || answers.buffer.length < asked.size()*TOKENS*4) answers = room_for(asked.size()*TOKENS*4);
                if (asked[i] >= c.first && asked[i] < c.first + c.n) p.step("table", output.rows32 ? "long_table_32" : "long_table", {output.data, text, answers + i*TOKENS*4}, grid(TOKENS/16, 1), lanes, Args{WIDTH, TOKENS, 1, asked[i] - c.first, TOKENS, 0, 0});
            }
            p.wait();
            continue;
        }
        const Parts & l = layers[size_t(number)];
        join(pieces[size_t(piece)], number ? layers[size_t(number) - 1].feed_post : Span{}, l.attn_norm, number == 0);
        if (number) look(number - 1, piece);
        if (const auto to = store.taken.find(number); to != store.taken.end()) {
            const auto & c = pieces[size_t(piece)];
            const int skipped = std::max(0, store.from - c.first);
            if (skipped < c.n) p.step("for the draft", "long_taken", {c.stream + size_t(skipped)*WIDTH*4, to->second + size_t(c.first + skipped - store.from)*WIDTH*4}, each(c.n - skipped), lanes, Args{WIDTH, 0, c.n, 0, 0, 0, 0});
        }
        p.check = checks + size_t(piece)*sizeof(core::Check);
        attention(p, number, pieces[size_t(piece)], store.keep(number), spare(step));
        if (!spare(step)) join(pieces[size_t(piece)], l.attn_post, l.feed_norm, false);
        if (due && behind) middle(step - after);
        open(step);
        if (!after) middle(step);
    }
    p.step("table", output.rows32 ? "long_table_32" : "long_table", {output.data, text, scores}, grid(TOKENS/16, rows_wanted), lanes, Args{WIDTH, TOKENS, rows_wanted, pieces[size_t(count) - 1].n - rows_wanted, TOKENS, 0, 0});
    const float * all = ended(true);
    total = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    const auto sum = [](const std::vector<core::Lane::Time> & all) { double s = 0; for (const auto & t : all) s += t.to - t.from; return s; };
    graphics_times = p.times;
    chip = sum(p.times); neural_time = sum(neural.times); cores_time = sum(cores.times);
    steps = p.steps;
    return all;
}

}  // namespace muse
