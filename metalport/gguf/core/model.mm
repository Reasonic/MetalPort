#include "model.h"
#include "round.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace core {

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<Kind> & kinds() { static std::vector<Kind> list; return list; }
std::unique_ptr<Model> open_model(Engine & engine, const std::string & path, int room, bool exact) {
    const std::string name = File(path).texts["general.architecture"];
    for (const auto & k : kinds()) if (name == k.architecture) return k.make(engine, path, room, exact);
    fail("The new engine can't do models of the kind \"%s\" yet", name.c_str());
}

// CORE_NO and CORE_ONLY, see core.h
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
static const Order & order_of(const std::string & name) {
    for (const auto & o : orders()) if (name == o.name) return o;
    fail("no order %s", name.c_str());
}

void Model::expect(const char * front, const std::map<std::string, double> & values) const {
    for (const auto & [key, value] : values) {
        auto it = file.numbers.find(front + key);
        if (it == file.numbers.end() || std::abs(it->second - value) > 1e-6*std::abs(value)) fail("This model file is not one the new engine was made for: it has another %s", key.c_str());
    }
}

void Model::expect(const char * front, const char * key, const std::vector<double> & list) const {
    const auto it = file.lists.find(std::string(front) + key);
    if (it == file.lists.end() || it->second.size() < list.size() || !std::equal(list.begin(), list.end(), it->second.begin())) fail("This model file is not one the new engine was made for: it has another %s", key);
}
// What nobody asks for would be left out without a word, and the answers could be nonsense
void Model::no_more(const std::vector<std::string> & fronts, int layers) const {
    for (const auto & [name, p] : file.tensors) {
        int n = -1, used = 0;
        const bool inside = sscanf(name.c_str(), "blk.%d.%n", &n, &used) == 1 && used;
        if (inside ? n < 0 || n >= layers : std::none_of(fronts.begin(), fronts.end(), [&name = name](const std::string & f) { return name.rfind(f, 0) == 0; }))
            fail("This model file is not one the new engine was made for: it also has %s", name.c_str());
    }
}

static std::string name_in_layer(std::string name) {
    for (const std::string tail : {".weight", ".bias"}) if (name.size() > tail.size() && name.compare(name.size() - tail.size(), std::string::npos, tail) == 0) { name.resize(name.size() - tail.size()); break; }
    return name;
}
void Model::fill(std::vector<Layer *> layers, Layer & end, const char * last) {
    for (size_t i = 0; i < layers.size(); ++i) layers[i]->number = int(i);
    blocks = std::max(blocks, int(layers.size()));
    end.number = -1;
    for (const auto & [name, p] : file.tensors) {
        int n = -1, used = 0;
        const bool inside = sscanf(name.c_str(), "blk.%d.%n", &n, &used) == 1 && used;
        if (inside ? n >= int(layers.size()) : name.rfind(last, 0) != 0) continue;
        Tensor t; t.type = p.type; std::copy(p.ne, p.ne + 3, t.ne);
        if (!(inside ? *layers[size_t(n)] : end).weights.emplace(name_in_layer(name.substr(size_t(used))), t).second) fail("The model file has %s twice", name.c_str());
        filled += p.bytes;
    }
}
void Model::agree(const std::vector<Layer *> & layers, const std::vector<Weight> & wanted) const {
    for (const Layer * l : layers) {
        const std::string front = l->number < 0 ? "" : "blk." + std::to_string(l->number) + ".";
        int have[4] = {}, all[4] = {};
        for (const auto & w : wanted) {
            ++all[w.group];
            const auto it = l->weights.find(w.name);
            if (it == l->weights.end()) { if (!w.group) fail("This model file is not one the new engine was made for: it has no %s%s", front.c_str(), w.name); continue; }
            ++have[w.group];
            const Tensor & t = it->second;
            if (("," + std::string(w.types) + ",").find("," + t.type + ",") == std::string::npos) fail("This model file is not one the new engine was made for: %s%s has the format %s, not %s", front.c_str(), w.name, t.type.c_str(), w.types);
            for (size_t d = 0; d < 3; ++d) if (t.ne[d] != (d < w.ne.size() ? w.ne[d] : 1)) fail("This model file is not one the new engine was made for: %s%s has another size", front.c_str(), w.name);
        }
        for (const auto & [name, t] : l->weights) if (std::none_of(wanted.begin(), wanted.end(), [&](const Weight & w) { return name == w.name; })) fail("This model file is not one the new engine was made for: it also has %s%s", front.c_str(), name.c_str());
        const bool one = have[1] == all[1] && !have[2], other = have[2] == all[2] && !have[1];
        if ((have[3] && have[3] != all[3]) || ((all[1] || all[2]) && !one && !other)) fail("This model file is not one the new engine was made for: layer %d is incomplete", l->number);
    }
}
const File::Place & Model::place(const Layer & layer, const std::string & name) const {
    const std::string front = layer.number < 0 ? "" : "blk." + std::to_string(layer.number) + ".";
    for (const char * tail : {".weight", ".bias", ""}) if (auto it = file.tensors.find(front + name + tail); it != file.tensors.end()) return it->second;
    fail("the file has no %s%s", front.c_str(), name.c_str());
}
const std::vector<uint8_t> & Model::bytes(const Layer & layer, const std::string & name) {
    auto & b = raw[name];
    if (b.empty()) { const auto & p = place(layer, name); b.resize(p.bytes); file.read(p, b.data()); }
    return b;
}
bool Model::orders_fit(const Way & way, const Layer & layer) {
    for (const auto & [name, order] : way.orders) {
        if (order == "file") continue;
        const auto & o = order_of(order);
        if (o.fits && !o.fits(layer[name.c_str()], bytes(layer, name).data())) return false;
    }
    return true;
}

// The order of the weights follows from the best way at 8 rows, then 4, 2, 1 and the rest: every other way of the part has to use the same.
const Choice * Model::choose(const char * part, Layer & layer, const char * other) {
    choices.push_back(std::make_unique<Choice>(Choice{part}));
    auto & c = *choices.back();
    std::vector<const Way *> list;
    for (const auto & w : ways()) if (!strcmp(w.part, part) && (!exact || w.exact) && w.tokens >= room && allowed(w) && engine.has(w) && w.fits(engine.chip, layer) && orders_fit(w, layer)) list.push_back(&w);
    std::vector<int> sizes = {8, 4, 2, 1};
    for (int rows = 3; rows <= WIDEST; ++rows) if (rows != 4 && rows != 8) sizes.push_back(rows);
    const Way * leader = nullptr;
    for (int rows : sizes) for (const Way * w : list) {
        if (rows < w->from || rows > w->to || (leader && !same_orders(*w, *leader))) continue;
        if (!leader) leader = w;
        c.at[rows] = w;
        break;
    }
    if (!leader && other) { choices.pop_back(); return choose(other, layer); }
    if (!leader) fail("The new engine has no kernels for %s on this Mac%s%s", part, engine.notes.empty() ? "" : ". These don't compile: ", engine.notes.c_str());
    for (const auto & [name, order] : leader->orders) if (auto it = layer.weights.find(name); it != layer.weights.end()) it->second.order = order;
    return &c;
}

void Model::load(Layer & layer) {
    size_t all = 0;
    for (auto & [name, t] : layer.weights) {
        const size_t size = t.order == "file" ? row_bytes(t.type, t.ne[0])*size_t(t.ne[1]*t.ne[2]) : order_of(t.order).bytes(t);
        t.data.at = all; all += (size + 16383)/16384*16384;
    }
    id<MTLBuffer> b = engine.room(all);
    resident += all;
    std::vector<std::pair<const std::string *, Tensor *>> ordered;
    for (auto & [name, t] : layer.weights) {
        t.data.buffer = b;
        if (t.order == "file") file.read(place(layer, name), (uint8_t *) b.contents + t.data.at);
        else { bytes(layer, name); ordered.push_back({&name, &t}); }
    }
    const bool test = getenv("CORE_CHECK_ORDER");
    dispatch_apply(ordered.size(), DISPATCH_APPLY_AUTO, ^(size_t i) {
        const auto & [name, t] = ordered[i];
        const auto & from = raw.at(*name);
        const auto & o = order_of(t->order);
        auto * to = (uint8_t *) b.contents + t->data.at;
        o.make(engine.chip, *t, from.data(), to);
        if (!test || !o.back) return;
        std::vector<uint8_t> back(from.size());
        o.back(engine.chip, *t, to, back.data());
        if (back != from) fail("order %s loses something of %s", t->order.c_str(), name->c_str());
    });
    raw.clear();
    engine.ready->add({b});
    engine.ready->touch();          // the first question comes soon after the model opens, or not for a long time
}

void Model::plan(std::vector<std::pair<Span *, size_t>> places) {
    size_t all = 0;
    for (auto & [s, n] : places) { s->at = all; all += (n + 16383)/16384*16384; }
    id<MTLBuffer> b = engine.room(all);
    for (auto & [s, n] : places) s->buffer = b;
    resident += all;
}

// The buffer of the checks: the whole one, one for each guest, two for the wanted rows (whole and chat). Two for each set of a piece (in_sets), its lines, and the sets' lines
constexpr size_t SETS = WIDEST/ROWS + 1, SET_CHECKS = 512, LINES = SET_CHECKS + (SETS*2*sizeof(Check) + 255)/256*256, SET_LINES = LINES + WIDEST*sizeof(Line);
static_assert((CHATS + 3)*sizeof(Check) <= SET_CHECKS);
Model::Pass::~Pass() { if (buffer && e.enc) [e.enc endEncoding]; }
void Model::Pass::begin() {
    if (model.engine.trace) return;
    buffer = [model.engine.queue commandBufferWithUnretainedReferences];
    if (!model.engine.stamps) open(nullptr);
}
constexpr size_t LOOK_LINE = 128, LOOK_STEPS = 512;             // steps of two layers. If there are more, the rest of them runs in any case
static size_t look_gates(int looks) { return (size_t(looks)*(LOOK_LINE + 4) + 255)/256*256; }
void Model::Pass::look() {
    const int at = looks++, all = (model.blocks + 1)/2, n = e.rows, r = e.round;
    if (!model.signs.buffer) model.signs.buffer = model.engine.room(look_gates(all) + size_t(all)*2*LOOK_STEPS*12);
    if (!at) memset(model.signs.buffer.contents, 0, size_t(all)*LOOK_LINE);
    gate = {model.signs + look_gates(all) + size_t(at)*2*LOOK_STEPS*12, {}, {}, int(LOOK_STEPS), 0};
    gate.real = gate.wanted + LOOK_STEPS*12;
    e.gate = nullptr;
    e.rows = e.round = 1;                                       // one pipeline for all lengths
    e.wait();                                                   // not before the steps so far are through, or it would look too early
    e.step("prompt: stop sign", "piece_gate", {model.signs + size_t(at)*LOOK_LINE, model.signs + size_t(all)*LOOK_LINE, gate.wanted, gate.real}, {1, 1, 1}, {LOOK_STEPS, 1, 1}, uint32_t(at));
    e.wait();
    e.rows = n; e.round = r;
    e.gate = &gate;
}
void Model::Pass::open(const char * name) {
    if (name) {
        MTLComputePassDescriptor * d = [MTLComputePassDescriptor computePassDescriptor];
        d.dispatchType = MTLDispatchTypeConcurrent;
        auto * a = d.sampleBufferAttachments[0];
        a.sampleBuffer = model.engine.stamps;
        a.startOfEncoderSampleIndex = 2*stamped.size(); a.endOfEncoderSampleIndex = 2*stamped.size() + 1;
        stamped.push_back(name);
        need(stamped.size() <= 1024, "too many parts for the time stamps");
        e.enc = [buffer computeCommandEncoderWithDescriptor:d];
    } else e.enc = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [e.enc waitForFence:model.engine.fence];
    if (!e.held.empty()) [e.enc useResources:e.held.data() count:e.held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    e.open = e.bound = false;
}
void Model::Pass::commit() {
    if (model.engine.trace) return;
    if (e.enc) { [e.enc updateFence:model.engine.fence]; [e.enc endEncoding]; e.enc = nil; }
    [buffer commit];
    model.engine.ready->touch();
    model.times.sent = now() - began;
    if (!later) return;
    // also if it fails: the chip must not wait forever
    struct Signal { Model & m; ~Signal() { m.brought.signaledValue = m.halts; } } signal{model};
    const double from = now();
    // the chip still works on the piece, and with buffers that nobody else keeps. So an error has to wait for it
    try { later(); } catch (...) { model.brought.signaledValue = model.halts; [buffer waitUntilCompleted]; throw; }
    later = nullptr;
    model.times.fetched = now() - from;
}
void Model::Pass::halt() {
    if (!model.brought) model.brought = [model.engine.chip.device newSharedEvent];
    if (e.enc) { [e.enc updateFence:model.engine.fence]; [e.enc endEncoding]; e.enc = nil; }
    [buffer encodeWaitForEvent:model.brought value:++model.halts];
    if (!model.engine.stamps) open(nullptr);
}
void Model::Pass::pause(id<MTLSharedEvent> tell, uint64_t value) {
    if (e.enc) { [e.enc updateFence:model.engine.fence]; [e.enc endEncoding]; e.enc = nil; }
    const bool gone = fault("turn");
    lost = lost || gone;
    if (!gone) [buffer encodeSignalEvent:tell value:value];
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> b) { if (gone || b.error) tell.signaledValue = uint64_t(1) << 62; }];
    [buffer commit];
    model.engine.ready->touch();
    sent.push_back(buffer);
    buffer = nil;
}
void Model::Pass::resume(id<MTLSharedEvent> until, uint64_t value) {
    buffer = [model.engine.queue commandBufferWithUnretainedReferences];
    if (until) [buffer encodeWaitForEvent:until value:value];
    open(nullptr);
}
void Model::Pass::finish() {
    if (model.engine.trace) return;
    if (buffer) sent.push_back(buffer);
    for (id<MTLCommandBuffer> b : sent) [b waitUntilCompleted];
    for (id<MTLCommandBuffer> b : sent) {
        if (b.error) fail("a check failed: %s", b.error.localizedDescription.UTF8String);
        model.times.chip += (b.GPUEndTime - b.GPUStartTime)*1e3;
    }
    sent.clear();
    need(!lost, "a part of a piece was lost: a test wants it");
    if (stamped.empty()) return;
    NSData * data = [model.engine.stamps resolveCounterRange:NSMakeRange(0, 2*stamped.size())];
    const auto * s = (const MTLCounterResultTimestamp *) data.bytes;
    for (size_t i = 0; i < stamped.size(); ++i) {
        // from the end of the part before, so that the gaps between parts belong to somebody
        auto & t = model.engine.times[stamped[i]];
        t.first += double(s[2*i + 1].timestamp - (i ? s[2*i - 1].timestamp : s[0].timestamp))/1e9; ++t.second;
    }
    stamped.clear();
}
void Model::Pass::part(const Choice * c, const Layer & l, const Places & p, bool last) {
    const int n = last ? wanted : rows;
    const Way * w = c->at[n];
    const bool sets = model.sets(c, n);
    if (sets && e.engine->walking) return;                      // the small pieces have asked for these kernels
    if (sets) w = c->at[ROWS];
    if (!w) fail("no way for %s with %d rows", c->part, n);
    e.round = w->round;
    static const bool gated = !getenv("CORE_GATE") || atoi(getenv("CORE_GATE"));       // as in Rounds::encode
    if (gated && model.stops() && rows > 2*ROWS && wanted < rows && l.number == 2*looks && !model.engine.stamps && !model.engine.trace && !model.watch) look();
    if (model.engine.stamps && buffer) open(w->name);
    // Other checks for a while: the whole one and that of its only chat
    const Span all = e.checks;
    const int counts[2] = {e.counts[0], e.counts[1]};
    const auto other = [&](Span checks, int whole, int chat) { e.checks = checks; e.counts[0] = whole; e.counts[1] = chat; e.chat(-1); };
    if (beside) { beside(e); beside = nullptr; }
    if (sets) {
        int from = 0, turn = p.guests[0].turn;
        size_t number = 0;
        for (const int rows : sets_of(n)) {
            const Way * way = c->at[rows];
            if (!way) fail("no way for %s with %d rows", c->part, rows);
            other(all + SET_CHECKS + number++*2*sizeof(Check), rows, rows);
            e.round = way->round;
            model.set(*this, *way, l, p, from, rows, turn, p.guests[0].tokens - n + from + rows, all + SET_LINES + size_t(from)*sizeof(Line));
            e.wait();
            from += rows; turn ^= 1;
        }
    } else {
        if (last && wanted < rows) other(all + (CHATS + 1)*sizeof(Check), n, n); else e.chat(-1);
        w->encode(e, l, p, n);
        e.wait();
    }
    other(all, counts[0], counts[1]);
    if (model.engine.stamps && buffer) { [e.enc updateFence:model.engine.fence]; [e.enc endEncoding]; e.enc = nil; }
    if (model.watch) { commit(); finish(); begin(); }
}
void Model::Pass::show(const char * name, int layer, Span v, int width) { if (model.watch) model.watch(name, layer, values(v), width); }

std::vector<int> Model::sets_of(int rows) {
    std::vector<int> all;
    for (; rows > 0; rows -= ROWS) all.push_back(std::min(rows, ROWS));
    if (all.size()%2) return all;
    size_t i = all.size() - 1;
    while (all[i] < 2) --i;                                     // only the last one can have a single row
    all.insert(all.begin() + long(i) + 1, all[i]/2);
    all[i] -= all[i + 1];
    return all;
}

void Chat::own(Engine & engine, const std::vector<Shelf> & shelves) {
    const size_t count = size_t((room + BLOCK - 1)/BLOCK);
    id<MTLBuffer> list = engine.room(shelves.size()*count*8);
    auto * to = (uint64_t *) list.contents;
    for (const auto & s : shelves) {
        id<MTLBuffer> blocks = engine.room(count*s.bytes*BLOCK);
        tables.push_back({list, tables.size()*count*8});
        held.push_back(blocks);
        for (size_t i = 0; i < count; ++i) *to++ = blocks.gpuAddress + i*s.bytes*BLOCK;
    }
}

void Model::settle(std::initializer_list<const Choice *> last) {
    if (const char * v = getenv("CORE_PIECE"); v && in_sets()) { most = atoi(v); need(most >= ROWS && most <= WIDEST, "CORE_PIECE is a number of rows"); return; }
    // the most that every part can do in one
    const auto all_can = [&](int upto) {
        for (const auto & c : choices) if (std::find(last.begin(), last.end(), c.get()) == last.end()) for (int rows = 1; rows <= upto; ++rows) if (!c->at[rows]) return false;
        return true;
    };
    most = all_can(WIDEST) ? WIDEST : all_can(PIECE) ? PIECE : ROWS;
}

void Model::walk() {
    engine.walk([&] {
        const auto one = chat(false);
        one->tables.resize(shelves.size());
        const auto check = [&](int chats, int rows, int wanted, bool open, int front = 0) {
            Pass pass{*this, {}, rows, wanted, 0, nil, {}};
            Places guests;
            std::vector<Part> parts;
            const int each = rows/chats;
            pass.e.engine = &engine; pass.e.counts[0] = rows; guests.chats = chats;
            for (int i = 0; i < chats; ++i) { pass.e.counts[i + 1] = each; guests.guests[i] = {i*each, each, front + each, 0, open}; parts.push_back({one.get(), nullptr, each, open}); }
            encode(pass, parts, guests);
        };
        for (int chats = 1; chats <= CHATS; ++chats) for (int each : {ROWS/chats, 1}) check(chats, chats*each, chats*each, true);        // rounds come first: every answer needs them
        for (int rows = 1; rows <= ROWS; ++rows) check(1, rows, rows, true);
        for (int rows = 1; rows <= most; ++rows) check(1, rows, 1, false);
        // Behind many tokens some parts take other steps: Qwen4's attention chooses among more than 2,048. Before this, the first long prompt and the first round behind it had to wait for these kernels
        const int front = std::min(room, 4096) - PIECE;
        if (front <= 0) return;
        for (int chats = 1; chats <= CHATS; ++chats) for (int each : {ROWS/chats, 1}) check(chats, chats*each, chats*each, true, front);
        for (int rows = 1; rows <= ROWS; ++rows) check(1, rows, rows, true, front);
        for (int rows = 1; rows <= std::min(most, 64); ++rows) check(1, rows, 1, false, front);
    });
}

Places Model::number(Pass & pass, id<MTLBuffer> __strong & checks, const std::vector<Part> & parts, int wanted) {
    need(!parts.empty() && parts.size() <= CHATS, "number of chats");
    if (!checks) checks = engine.room(SET_LINES + WIDEST*sizeof(Line));
    Places guests;
    guests.chats = int(parts.size());
    guests.lines = {checks, LINES};
    auto * c = (Check *) checks.contents;
    auto * line = (Line *) ((char *) checks.contents + LINES);
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & p = parts[i];
        need(p.count > 0 && pass.rows + p.count <= most, "number of rows");
        need(p.chat->stored + p.count <= p.chat->room, "no room in the chat for these rows");
        c[i + 1] = {uint32_t(p.count), uint32_t(p.chat->stored), uint32_t(p.chat->stored), uint32_t(p.chat->kept), uint32_t(1 - p.chat->turn), p.open, uint32_t(pass.rows), 0};
        guests.guests[i] = {pass.rows, p.count, p.chat->stored + p.count, 1 - p.chat->turn, p.parents != nullptr};
        need(!p.parents || (p.open && p.count <= ROWS), "a tree of rows that can't be taken back, or of too many");
        const Line * own = line;
        for (int r = 0; r < p.count; ++r) {
            const int parent = p.parents ? p.parents[r] : std::max(0, r - 1);
            need(parent >= 0 && (parent < r || !r), "a row continues an earlier one");
            *line++ = !p.parents || !r ? Line{uint32_t(p.tokens[r]), uint32_t(r), uint32_t(parent), r < 31 ? (2u << r) - 1 : ~0u} : Line{uint32_t(p.tokens[r]), own[parent].depth + 1, uint32_t(parent), own[parent].sees | 1u << r};
        }
        if (only) c[i + 1].rows = std::min(c[i + 1].rows, uint32_t(only));
        pass.e.counts[i + 1] = p.count;
        pass.rows += p.count;
    }
    pass.wanted = wanted ? wanted : pass.rows;
    need(pass.wanted <= ROWS, "scores of too many rows");
    c[0] = {}; c[0].rows = uint32_t(pass.rows); c[0].open = c[1].open;
    c[CHATS + 1] = c[0]; c[CHATS + 1].rows = uint32_t(pass.wanted);
    c[CHATS + 2] = c[1]; c[CHATS + 2].rows = uint32_t(pass.wanted);
    if (pass.wanted < pass.rows) { const uint32_t less = uint32_t(pass.rows - pass.wanted); c[CHATS + 2].stored += less; c[CHATS + 2].first += less; c[CHATS + 2].kept = 0; }
    if (pass.rows > ROWS && in_sets()) {
        need(parts.size() == 1 && !parts[0].open, "a long piece belongs to one chat and can't be taken back");
        auto * own = (Check *) ((char *) checks.contents + SET_CHECKS);
        auto * to = (Line *) ((char *) checks.contents + SET_LINES);
        uint32_t from = 0, turn = c[1].turn;
        for (const int rows : sets_of(pass.rows)) {
            own[0] = {}; own[0].rows = uint32_t(rows);
            own[1] = {uint32_t(rows), c[1].stored + from, c[1].first + from, from ? 0 : c[1].kept, turn, 0, 0, 0};
            for (int r = 0; r < rows; ++r) *to++ = {uint32_t(parts[0].tokens[from + uint32_t(r)]), uint32_t(r), uint32_t(std::max(0, r - 1)), (2u << r) - 1};
            own += 2; from += uint32_t(rows); turn ^= 1;
        }
    }
    pass.e.engine = &engine; pass.e.checks = {checks, 0}; pass.e.counts[0] = pass.rows;
    hold(parts, pass.e.held);
    return guests;
}
void Model::send(const std::vector<Part> & parts, int wanted, const Follow & follow, bool silent) {
    need(reading.empty() && !going, "a piece of a prompt is still under way");
    const double began = now();
    times = {};
    auto sending = std::make_unique<Pass>(Pass{*this, {}, 0, 0, began, nil, {}});
    Pass & pass = *sending;
    pass.silent = silent && !watch;
    const Places guests = number(pass, checks, parts, wanted);
    pass.begin();
    encode(pass, parts, guests);
    if (follow.steps) {
        if (!pass.e.enc && !engine.trace) pass.open("prompt: draft");       // with CORE_PARTS the last part has closed its encoder
        pass.e.chat(-1);
        follow.steps(pass.e, guests, *lend().taken, 0);
    }
    pass.commit();
    going = std::move(sending);
}
const float * Model::wait() {
    const auto pass = std::move(going);
    pass->finish();
    times.steps = pass->e.steps; times.waits = pass->e.waits;
    times.total = now() - pass->began;
    return scores();
}
void Model::ride(Encoder & e, const std::vector<Chat *> & chats, int each, const std::vector<int> & tokens, Span checks, Span lines) {
    const int rows = int(chats.size())*each;
    Pass pass{*this, e, rows, rows, 0, nil, {}};
    Places guests;
    guests.chats = int(chats.size());
    guests.lines = lines;
    pass.e.checks = checks;
    std::vector<Part> parts;
    for (size_t i = 0; i < chats.size(); ++i) { parts.push_back({chats[i], nullptr, each, true}); guests.guests[i] = {int(i)*each, each, tokens[i], 1 - chats[i]->turn, trees()}; }
    std::vector<id<MTLResource>> held;
    hold(parts, held);
    if (!engine.trace) [e.enc useResources:held.data() count:held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    pass.e.held.insert(pass.e.held.end(), held.begin(), held.end());
    encode(pass, parts, guests);
    e = pass.e;
}
void Model::count(const std::vector<Part> & parts) { for (const auto & p : parts) { p.chat->turn ^= 1; p.chat->stored += p.count; p.chat->kept = p.open ? p.count : 0; } }
const float * Model::repeat(const std::vector<Part> & parts) { send(parts, 0); return wait(); }
void Model::keep(Chat & chat, const std::vector<int> & path) {
    need(!path.empty() && path[0] == 0 && int(path.size()) <= chat.kept && chat.kept <= ROWS && !going, "the path of a tree's rows");
    id<MTLBuffer> b = [engine.chip.device newBufferWithLength:2048 options:MTLResourceStorageModeShared];
    auto * c = (Check *) b.contents;
    const uint32_t before = uint32_t(chat.stored - chat.kept), rows = uint32_t(chat.kept);
    c[0] = c[1] = {rows, before, before, 0, uint32_t(chat.turn), 1, 0, 0};
    auto * record = (Record *) ((char *) b.contents + 1024);
    record->kept = uint32_t(path.size()); record->rows = rows;
    for (size_t i = 0; i < path.size(); ++i) { need(!i || (path[i] > path[i - 1] && path[i] < chat.kept), "the path of a tree's rows"); record->path[i] = uint32_t(path[i]); }
    Pass pass{*this, {}, int(rows), int(rows), now(), nil, {}};
    pass.e.engine = &engine; pass.e.checks = {b, 0}; pass.e.counts[0] = pass.e.counts[1] = int(rows);
    hold({{&chat, nullptr, int(rows), true}}, pass.e.held);
    pass.begin();
    if (!pass.e.enc && !engine.trace) pass.open("tree: the path stays");
    pass.e.chat(0);
    gather(pass.e, chat, {b, 1024});
    pass.commit();
    pass.finish();
    stay(chat, int(before), path);
    chat.take_back(chat.kept - int(path.size()));
}
const float * Model::check(const std::vector<Part> & parts) {
    const float * s = repeat(parts);
    count(parts);
    return s;
}
void Model::start(Chat & chat, const int32_t * ids, int count, Follow follow, int guesses, bool scores) {
    need(reading.empty(), "a piece of a prompt is still under way");
    need(count > 0 && count <= piece(count, chat.stored), "number of tokens in a piece");
    need(chat.stored + count <= chat.room, "no room in the chat for this prompt");
    need(!guesses || (can_guess() && guesses > 0 && guesses < std::min(count, ROWS)), "number of guesses");
    guessed = guesses;
    if (count >= long_from(chat.stored)) { tokens.assign(ids, ids + count); ids = tokens.data(); later = std::move(follow); }
    else send({{&chat, ids, count, false}}, 1 + guesses, follow, !scores && !guesses);
    reading = {{&chat, ids, count, false}};
}
const float * Model::finish(const Stop & stop) {
    need(!reading.empty(), "no piece of a prompt is under way");
    const auto parts = std::move(reading);
    reading.clear();
    bool wanted = true;
    const float * s = nullptr;
    if (going) {
        // A long piece of a model that can't stop runs to its end and counts: in sets it has already written over what the chat had before
        if (stop && (stops() || parts[0].count <= ROWS)) while (going->buffer && going->buffer.status < MTLCommandBufferStatusCompleted && (wanted = !stop())) usleep(1000);
        if (!wanted) for (int i = 0; i < going->looks; ++i) *(volatile uint32_t *) ((char *) signs.buffer.contents + size_t(i)*LOOK_LINE) = 1;
        s = wait();
    } else {
        const Follow follow = std::move(later);
        later = {};
        const double began = now();
        s = read_together(*parts[0].chat, parts[0].tokens, parts[0].count, 1 + guessed, follow, stop);
        times = {}; times.total = now() - began;
        wanted = s;
    }
    if (wanted) { count(parts); parts[0].chat->kept = guessed; }
    return wanted ? s : nullptr;
}
const float * Model::read(Chat & chat, const int32_t * ids, int all) {
    const float * s = nullptr;
    soon(chat, ids, all);
    for (int at = 0, n; at < all; at += n) { const int before = chat.stored, some = piece(all - at, before); start(chat, ids + at, some, {}, 0, at + some == all); s = finish(); n = chat.stored - before; }       // 0: the Neural Engine failed, so the GPU reads them
    return s;
}
Places Model::rows_behind(Encoder & e, id<MTLBuffer> numbers, int first, int rows) {
    auto * c = (Check *) numbers.contents;
    c[0] = c[1] = Check{uint32_t(rows), uint32_t(first), uint32_t(first), 0, 0, 0, 0, 0};
    auto * line = (Line *) ((char *) numbers.contents + 1024);
    for (int r = 0; r < rows; ++r) line[r] = {0, uint32_t(r), uint32_t(std::max(0, r - 1)), ~0u};
    Places guests;
    guests.lines = {numbers, 1024};
    guests.guests[0] = {0, rows, first + rows, 0};
    e.checks = {numbers, 0}; e.counts[0] = e.counts[1] = rows;
    return guests;
}
void Model::behind(Chat & chat, int first, int rows, const std::map<int, Span> & streams, const Follow & follow) {
    need(rows > 0 && !going, "rows behind a piece");
    id<MTLBuffer> b = [engine.chip.device newBufferWithLength:1024 + size_t(rows)*sizeof(Line) options:MTLResourceStorageModeShared];
    Pass pass{*this, {}, rows, rows, now(), nil, {}};
    pass.e.engine = &engine;
    const Places guests = rows_behind(pass.e, b, chat.stored + first, rows);
    pass.begin();
    if (!pass.e.enc && !engine.trace) pass.open("prompt: draft");
    pass.e.chat(-1);
    follow.steps(pass.e, guests, streams, first);
    pass.commit();
    pass.finish();
}

std::string Model::used(int rows) const {
    std::string all;
    for (const auto & c : choices) if (const Way * w = c->at[std::min(rows, c->at[rows] ? rows : ROWS)]; w && (all + " ").find(std::string(" ") + w->name + " ") == std::string::npos) all += std::string(" ") + w->name;
    return all;
}
void Model::list() const {
    std::vector<std::string> seen;
    for (const auto & c : choices) {
        std::string line = c->part;
        for (int rows = 1, from = 1; rows <= WIDEST; ++rows) {
            if (rows < WIDEST && c->at[rows + 1] == c->at[rows]) continue;
            if (c->at[rows]) line += "  " + std::to_string(from) + "-" + std::to_string(rows) + " " + c->at[rows]->name;
            from = rows + 1;
        }
        if (c->at[8]) for (const auto & [name, order] : c->at[8]->orders) line += "  (" + name + ": " + order + ")";
        if (std::find(seen.begin(), seen.end(), line) == seen.end()) seen.push_back(line);
    }
    for (const auto & line : seen) printf("  %s\n", line.c_str());
}

}  // namespace core
