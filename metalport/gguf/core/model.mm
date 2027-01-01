#include "model.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace core {

static const char * parts[] = {"mix", "delta", "attention", "experts", "ngram", "last"};
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// CORE_NO=delta.three,mix.two turns ways off. CORE_ONLY=delta.plain leaves only the named ways of the parts it names.
static bool listed(const char * variable, const std::string & name) {
    const char * v = getenv(variable);
    return v && ("," + std::string(v) + ",").find("," + name + ",") != std::string::npos;
}
static bool allowed(const Way & w) {
    if (listed("CORE_NO", w.name)) return false;
    const char * only = getenv("CORE_ONLY");
    return !only || ("," + std::string(only)).find("," + std::string(w.part) + ".") == std::string::npos || listed("CORE_ONLY", w.name);
}
static bool same_orders(const Way & a, const Way & b) {
    auto in = [](const Way & x, const Way & y) {
        for (const auto & [name, order] : x.orders) { auto it = y.orders.find(name); if ((it == y.orders.end() ? "file" : it->second) != order) return false; }
        return true;
    };
    return in(a, b) && in(b, a);
}

// The order of the weights follows from the best way at 4 rows, then 8, 2, 1 and the rest: every other way of the part has to use the same.
void Qwen4::choose(int part, Layer & layer, size_t at) {
    chosen[part].resize(std::max(chosen[part].size(), (at + 1)*(ROWS + 1)));
    const Way * leader = nullptr;
    for (int rows : {4, 8, 2, 1, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16}) for (const auto & w : ways()) {
        if (strcmp(w.part, parts[part]) || rows < w.from || rows > w.to || (exact && !w.exact) || w.tokens < room || !allowed(w) || !engine.has(w) || (leader && !same_orders(w, *leader)) ||
            !w.fits(engine.chip, layer)) continue;
        if (!leader) leader = &w;
        chosen[part][at*(ROWS + 1) + rows] = &w;
        break;
    }
    if (!leader) fail("no way for %s in layer %d", parts[part], layer.number);
    for (const auto & [name, order] : leader->orders) {
        auto it = layer.weights.find(name);
        if (it != layer.weights.end()) it->second.order = order;
    }
}
const Way & Qwen4::way(int part, size_t layer, int rows) const {
    const Way * w = chosen[part][layer*(ROWS + 1) + rows];
    if (!w) fail("no way for %s with %d rows", parts[part], rows);
    return *w;
}

static const Order * order_of(const std::string & name) {
    for (const auto & o : orders()) if (name == o.name) return &o;
    fail("no order %s", name.c_str());
}

void Qwen4::load(Layer & layer) {
    size_t bytes = 0;
    auto size = [](const Tensor & t) { return t.order == "file" ? row_bytes(t.type, t.ne[0])*size_t(t.ne[1]*t.ne[2]) : order_of(t.order)->bytes(t); };
    for (auto & [name, t] : layer.weights) { t.data.at = bytes; bytes += (size(t) + 16383)/16384*16384; }
    id<MTLBuffer> b = engine.room(bytes);
    resident += bytes;
    const std::string front = layer.number < 0 ? "" : "blk." + std::to_string(layer.number) + ".";
    for (auto & [name, t] : layer.weights) {
        t.data.buffer = b;
        auto it = file.tensors.find(front + name + ".weight");
        if (it == file.tensors.end()) it = file.tensors.find(front + name + ".bias");
        if (it == file.tensors.end()) it = file.tensors.find(front + name);
        auto * to = (uint8_t *) b.contents + t.data.at;
        if (t.order == "file") { file.read(it->second, to); continue; }
        std::vector<uint8_t> from(it->second.bytes);
        file.read(it->second, from.data());
        order_of(t.order)->make(engine.chip, t, from.data(), to);
        if (getenv("CORE_CHECK_ORDER")) {
            std::vector<uint8_t> back(from.size());
            order_of(t.order)->back(engine.chip, t, to, back.data());
            if (memcmp(back.data(), from.data(), from.size())) fail("order %s loses something of %s", t.order.c_str(), name.c_str());
        }
    }
}

Qwen4::Qwen4(Engine & engine, const std::string & path, int room, bool exact) : engine(engine), file(path), exact(exact), room((room + 63)/64*64) {
    for (const auto & [key, value] : std::map<std::string, double>{{"embedding_length", WIDTH}, {"hyper_connection.count", STREAMS}, {"hyper_connection.low_rank", LOW}, {"ssm.state_size", HEAD},
            {"ssm.group_count", KEYS}, {"ssm.time_step_rank", VALUES}, {"ssm.conv_kernel", WINDOW + 1}, {"attention.head_count", QUERIES}, {"attention.head_count_kv", SHARED},
            {"attention.key_length", WIDE}, {"expert_count", EXPERTS}, {"expert_used_count", CHOSEN}, {"expert_feed_forward_length", INNER}}) {
        auto it = file.numbers.find("qwen4exp." + key);
        if (it == file.numbers.end() || it->second != value) fail("this engine doesn't fit the model: %s", key.c_str());
    }
    const int count = int(file.numbers["qwen4exp.block_count"] - file.numbers["qwen4exp.nextn_predict_layers"]);
    need(count > 0, "no layers");
    layers.resize(size_t(count));
    end.number = -1;
    auto tensor = [&](const File::Place & p) { Tensor t; t.type = p.type; std::copy(p.ne, p.ne + 3, t.ne); return t; };
    for (const auto & [name, p] : file.tensors) {
        int n = -1, used = 0;
        std::string rest = name;
        if (sscanf(name.c_str(), "blk.%d.%n", &n, &used) == 1 && used) rest = name.substr(size_t(used));
        for (const char * tail : {".weight", ".bias"}) if (rest.size() > strlen(tail) && rest.compare(rest.size() - strlen(tail), std::string::npos, tail) == 0) { rest.resize(rest.size() - strlen(tail)); break; }
        if (used ? n < count : name.rfind("output", 0) == 0) (used ? layers[size_t(n)] : end).weights[rest] = tensor(p);
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        auto & l = layers[i];
        l.number = int(i); l.attention = l.weights.count("attn_q");
        choose(MIX, l, i);
        choose(l.attention ? ATTENTION : DELTA, l, i);
        choose(EXPERT, l, i);
        need(!l.weights.count("ple_key"), "the n-gram embeddings are not built yet: use a small test file");
        load(l);
        // states
        constexpr size_t F = 4, STATE = VALUES*HEAD*HEAD*F, WINDOWS = (WINDOW + ROWS)*CHANNELS*F, K = ROWS*KEYS*HEAD*F, V = ROWS*VALUES*HEAD*F, G = 2*ROWS*VALUES*F;
        if (l.attention) {
            const size_t each = size_t(this->room)*SHARED*WIDE*2, index = size_t(this->room)*HEAD*2;
            id<MTLBuffer> b = engine.room(2*each + 2*index);
            l.keep.k = {b, 0}; l.keep.v = {b, each}; l.keep.index = {b, 2*each}; l.keep.blocks = {b, 2*each + index};
        } else for (int t = 0; t < 2; ++t) {
            id<MTLBuffer> b = engine.room(STATE + WINDOWS + K + V + G);
            size_t at = 0;
            auto take = [&](size_t n) { Span s{b, at}; at += n; return s; };
            l.keep.state[t] = take(STATE); l.keep.window[t] = take(WINDOWS); l.keep.keys[t] = take(K); l.keep.values[t] = take(V); l.keep.gates[t] = take(G);
        }
    }
    choose(LAST, end, 0);
    load(end);
    // values of a check
    size_t at = 0;
    std::vector<std::pair<Span *, size_t>> all = {{&first.streams, ROWS*STREAMS*WIDTH*4}, {&first.added, ROWS*STREAMS*WIDTH*4}, {&first.owed, ROWS*WIDTH*4}, {&first.amount, 256}, {&first.next, 256},
        {&first.input, ROWS*WIDTH*4}, {&first.input16, ROWS*WIDTH*2}, {&first.scratch, Places::SCRATCH}, {&first.scores, size_t(ROWS)*TOKENS*4}};
    static_assert(ROWS*STREAMS*4 <= 256);
    for (auto & [s, n] : all) { s->at = at; at += (n + 16383)/16384*16384; }
    id<MTLBuffer> b = engine.room(at);
    for (auto & [s, n] : all) s->buffer = b;
    checks = engine.room(2*sizeof(Check));
    cached = ::open(path.c_str(), O_RDONLY);
    need(cached >= 0 && file.tensors.count("token_embd.weight") && file.tensors["token_embd.weight"].type == "Q5_K", "need token_embd in Q5_K");
}

void Qwen4::forget() {
    for (auto & l : layers) if (!l.attention) for (const auto & s : l.keep.state) memset(s.buffer.contents, 0, s.buffer.length);
    turn = stored = kept = 0;
}

void Qwen4::embed(int32_t token, float * to) const {
    need(token >= 0 && token < TOKENS, "token number");
    uint8_t row[WIDTH/256*176];
    need(pread(cached, row, sizeof row, off_t(file.tensors.at("token_embd.weight").at + size_t(token)*sizeof row)) == sizeof row, "reading the embedding failed");
    for (int b = 0; b < WIDTH/256; ++b) {
        const uint8_t * q = row + b*176, * s = q + 4, * high = q + 16, * low = q + 48;
        __fp16 d, least;
        memcpy(&d, q, 2); memcpy(&least, q + 2, 2);
        for (int j = 0; j < 8; ++j) {
            const int scale = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6) << 4, shift = j < 4 ? s[j + 4] & 63 : s[j + 4] >> 4 | (s[j] >> 6) << 4;
            for (int i = 0; i < 32; ++i) *to++ = float(d)*float(scale)*float((low[j/2*32 + i] >> 4*(j & 1) & 15) + (high[i] >> j & 1)*16) - float(least)*float(shift);
        }
    }
}

void Qwen4::run(const int32_t * tokens, int rows, bool open) {
    need(rows > 0 && rows <= ROWS && stored + rows <= room, "too many rows");
    const double began = now();
    Places p = first;
    for (int r = 0; r < rows; ++r) embed(tokens[r], (float *) ((char *) p.owed.buffer.contents + p.owed.at) + r*WIDTH);
    memset((char *) p.streams.buffer.contents + p.streams.at, 0, size_t(rows)*STREAMS*WIDTH*4);
    memset((char *) p.amount.buffer.contents + p.amount.at, 0, 256);
    const Check c{uint32_t(rows), uint32_t(stored), uint32_t(stored), uint32_t(kept), uint32_t(1 - turn), open, {0, 0}};
    memcpy(checks.contents, &c, sizeof c);
    engine.check = {checks, 0}; engine.rows = rows;
    p.tokens = stored + rows;
    p.turn = 1 - turn;
    id<MTLCommandBuffer> buffer = nil;
    Encoder e;
    e.engine = &engine;
    times = {};
    auto begin = [&] {
        if (engine.trace) return;
        buffer = [engine.queue commandBufferWithUnretainedReferences];
        e.enc = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        e.steps = 0; e.open = false;
    };
    auto finish = [&] {
        if (engine.trace) return;
        [e.enc endEncoding]; [buffer commit];
        times.sent = now() - began;
        [buffer waitUntilCompleted];
        if (buffer.error) fail("a check failed: %s", buffer.error.localizedDescription.UTF8String);
        times.chip += (buffer.GPUEndTime - buffer.GPUStartTime)*1e3;
    };
    auto part = [&](int which, size_t at, const Layer & layer) {
        way(which, at, rows).encode(e, layer, p, rows);
        e.wait();
        if (watch) { times.steps += e.steps; finish(); watch(parts[which], layer.number, p); begin(); }
    };
    begin();
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & l = layers[i];
        for (int half = 0; half < 2; ++half) {
            const int block = half ? EXPERT : l.attention ? ATTENTION : DELTA;
            p.second = half;
            p.input16.buffer = way(block, i, rows).input16 ? first.input16.buffer : nil;
            part(MIX, i, l);
            std::swap(p.streams, p.added);
            std::swap(p.amount, p.next);
            part(block, i, l);
        }
    }
    p.input16.buffer = nil;
    part(LAST, 0, end);
    finish();
    times.steps += e.steps; times.waits = e.waits;
    times.total = now() - began;
}

const float * Qwen4::repeat(const int32_t * tokens, int rows, bool open) {
    run(tokens, rows, open);
    return (const float *) ((const char *) first.scores.buffer.contents + first.scores.at);
}
const float * Qwen4::check(const int32_t * tokens, int rows, bool open) {
    const float * scores = repeat(tokens, rows, open);
    turn = 1 - turn; stored += rows; kept = open ? rows : 0;
    return scores;
}
void Qwen4::take_back(int rows) { need(rows >= 0 && rows <= kept, "only open rows can be taken back"); kept -= rows; stored -= rows; }

void Qwen4::list() const {
    for (int part = 0; part < PARTS; ++part) {
        std::string line;
        for (int rows = 1; rows <= ROWS; ++rows) for (size_t i = 0; i*(ROWS + 1) < chosen[part].size(); ++i) {
            const Way * w = chosen[part][i*(ROWS + 1) + size_t(rows)];
            if (!w) continue;
            const std::string one = std::string(" ") + std::to_string(rows) + ":" + w->name;
            if (line.find(one) == std::string::npos) line += one;
        }
        if (!line.empty()) printf("%s%s\n", parts[part], line.c_str());
    }
}

}  // namespace core
