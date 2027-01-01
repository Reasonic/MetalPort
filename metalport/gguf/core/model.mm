#include "model.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace core {

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<Kind> & kinds() { static std::vector<Kind> list; return list; }
std::unique_ptr<Model> open_model(Engine & engine, const std::string & path, int room, bool exact) {
    const std::string name = File(path).texts["general.architecture"];
    for (const auto & k : kinds()) if (name == k.architecture) return k.make(engine, path, room, exact);
    fail("this engine has no model for %s", name.c_str());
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
        if (it == file.numbers.end() || std::abs(it->second - value) > 1e-6*std::abs(value)) fail("this engine doesn't fit the file: %s", key.c_str());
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
        (inside ? *layers[size_t(n)] : end).weights[name_in_layer(name.substr(size_t(used)))] = t;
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
    for (int rows = 3; rows <= PIECE; ++rows) if (rows != 4 && rows != 8) sizes.push_back(rows);
    const Way * leader = nullptr;
    for (int rows : sizes) for (const Way * w : list) {
        if (rows < w->from || rows > w->to || (leader && !same_orders(*w, *leader))) continue;
        if (!leader) leader = w;
        c.at[rows] = w;
        break;
    }
    if (!leader && other) { choices.pop_back(); return choose(other, layer); }
    if (!leader) fail("no way for %s in layer %d", part, layer.number);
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

struct Model::Chain {
    std::mutex lock;
    std::condition_variable change;
    std::vector<id<MTLCommandBuffer>> all;
    size_t sent = 0, done = 0;
    bool closed = false, halted = false;
    void more() { while (!halted && sent < all.size() && sent - done < 2) [all[sent++] commit]; }        // `lock` is held
    bool over() const { return halted ? done == sent : closed && done == all.size(); }
    // When it is over: those that were never sent hold the chain, and it them. Their end calls their handlers, so `lock` must be free then
    void drop(Engine & engine) {
        std::vector<id<MTLCommandBuffer>> never;
        { const std::lock_guard<std::mutex> hold(lock); never.assign(all.begin() + long(sent), all.end()); all.resize(sent); }
        static const bool old = getenv("CORE_OLD_FENCE");           // for one trial: is the old fence still good after updates that were never sent?
        if (!never.empty() && !old) engine.fence = [engine.chip.device newFence];
    }
    static void add(std::shared_ptr<Chain> c, id<MTLCommandBuffer> b) {       // by value: a block keeps a reference as a reference, and this one outlives its caller
        [b addCompletedHandler:^(id<MTLCommandBuffer>) { const std::lock_guard<std::mutex> hold(c->lock); ++c->done; c->more(); c->change.notify_all(); }];
        const std::lock_guard<std::mutex> hold(c->lock);
        c->all.push_back(b);
        c->more();
    }
};
Model::Pass::~Pass() {
    if (buffer && e.enc) [e.enc endEncoding];
    if (!chain) return;
    std::unique_lock<std::mutex> hold(chain->lock);
    chain->halted = true;
    chain->change.wait(hold, [&] { return chain->over(); });
    hold.unlock();
    chain->drop(model.engine);
}
void Model::Pass::begin() {
    if (model.engine.trace) return;
    if (!chain) chain = std::make_shared<Chain>();
    buffer = [model.engine.queue commandBufferWithUnretainedReferences];
    if (!model.engine.stamps) open(nullptr);
}
void Model::Pass::close() {
    if (e.enc) { [e.enc updateFence:model.engine.fence]; [e.enc endEncoding]; e.enc = nil; }
    Chain::add(chain, buffer);
    buffer = nil;
    model.engine.ready->touch();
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
    close();
    const std::lock_guard<std::mutex> hold(chain->lock);
    chain->closed = true;
    model.times.sent = now() - began;
}
bool Model::Pass::finish(const Stop & stop) {
    if (model.engine.trace) return true;
    const auto c = std::move(chain);
    bool wanted = true;
    if (!stop && c->all.size() == 1) [c->all[0] waitUntilCompleted];
    else {
        std::unique_lock<std::mutex> hold(c->lock);
        while (!c->over()) {
            if (!stop || !wanted) { c->change.wait(hold); continue; }
            c->change.wait_for(hold, std::chrono::milliseconds(1));
            if (c->over()) break;
            hold.unlock(); wanted = !stop(); hold.lock();
            if (!wanted) c->halted = true;
        }
    }
    if (!wanted) c->drop(model.engine);
    for (size_t i = 0; i < c->sent; ++i) {
        if (c->all[i].error) fail("a check failed: %s", c->all[i].error.localizedDescription.UTF8String);
        model.times.chip += (c->all[i].GPUEndTime - c->all[i].GPUStartTime)*1e3;
    }
    if (stamped.empty()) return wanted;
    NSData * data = [model.engine.stamps resolveCounterRange:NSMakeRange(0, 2*stamped.size())];
    const auto * s = (const MTLCounterResultTimestamp *) data.bytes;
    for (size_t i = 0; i < stamped.size(); ++i) {
        // from the end of the part before, so that the gaps between parts belong to somebody
        auto & t = model.engine.times[stamped[i]];
        t.first += double(s[2*i + 1].timestamp - (i ? s[2*i - 1].timestamp : s[0].timestamp))/1e9; ++t.second;
    }
    stamped.clear();
    return wanted;
}
void Model::Pass::part(const Choice * c, const Layer & l, const Places & p, bool last) {
    const int n = last ? wanted : rows;
    const Way * w = c->at[n];
    if (!w) fail("no way for %s with %d rows", c->part, n);
    e.round = w->round;
    if (cut < cuts && l.number > 0 && l.number*cuts >= cut*model.blocks) { close(); begin(); ++cut; }
    if (model.engine.stamps && buffer) open(w->name);
    if (last && wanted < rows) { e.check = e.checks + (CHATS + 1)*sizeof(Check); e.rows = n; e.bound = false; }
    else e.chat(-1);
    w->encode(e, l, p, n);
    e.wait();
    if (model.engine.stamps && buffer) { [e.enc updateFence:model.engine.fence]; [e.enc endEncoding]; e.enc = nil; }
    if (model.watch) { commit(); finish(); begin(); }
}
void Model::Pass::show(const char * name, int layer, Span v, int width) { if (model.watch) model.watch(name, layer, values(v), width); }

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
    most = PIECE;
    for (const auto & c : choices) if (std::find(last.begin(), last.end(), c.get()) == last.end()) for (int rows = 1; rows <= PIECE; ++rows) if (!c->at[rows]) { most = ROWS; return; }
}

void Model::walk() {
    engine.walk([&] {
        const auto one = chat(false);
        one->tables.resize(shelves.size());
        const auto check = [&](int chats, int rows, int wanted, bool open) {
            Pass pass{*this, {}, rows, wanted, 0, nil, {}};
            Places guests;
            std::vector<Part> parts;
            const int each = rows/chats;
            pass.e.engine = &engine; pass.e.counts[0] = rows; guests.chats = chats;
            for (int i = 0; i < chats; ++i) { pass.e.counts[i + 1] = each; guests.guests[i] = {i*each, each, each, 0, open}; parts.push_back({one.get(), nullptr, each, open}); }
            encode(pass, parts, guests);
        };
        for (int chats = 1; chats <= CHATS; ++chats) for (int each : {ROWS/chats, 1}) check(chats, chats*each, chats*each, true);        // rounds come first: every answer needs them
        for (int rows = 1; rows <= ROWS; ++rows) check(1, rows, rows, true);
        for (int rows = 1; rows <= most; ++rows) check(1, rows, 1, false);
    });
}

// The buffer of the checks: the whole one, one for each guest, one for the wanted rows, then the lines.
void Model::send(const std::vector<Part> & parts, int wanted, const Follow & follow) {
    constexpr size_t LINES = 1024;
    static_assert((CHATS + 2)*sizeof(Check) <= LINES);
    need(!parts.empty() && parts.size() <= CHATS, "number of chats");
    need(reading.empty() && !going, "a piece of a prompt is still under way");
    const double began = now();
    times = {};
    if (!checks) checks = engine.room(LINES + PIECE*sizeof(Line));
    auto sending = std::make_unique<Pass>(Pass{*this, {}, 0, 0, began, nil, {}});
    Pass & pass = *sending;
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
        guests.guests[i] = {pass.rows, p.count, p.chat->stored + p.count, 1 - p.chat->turn};
        for (int r = 0; r < p.count; ++r) *line++ = {uint32_t(p.tokens[r]), uint32_t(r), uint32_t(std::max(0, r - 1)), r < 31 ? (2u << r) - 1 : ~0u};
        pass.e.counts[i + 1] = p.count;
        pass.rows += p.count;
    }
    pass.wanted = wanted ? wanted : pass.rows;
    need(pass.wanted <= ROWS, "scores of too many rows");
    c[0] = {}; c[0].rows = uint32_t(pass.rows); c[0].open = c[1].open;
    c[CHATS + 1] = c[0]; c[CHATS + 1].rows = uint32_t(pass.wanted);
    pass.e.engine = &engine; pass.e.checks = {checks, 0}; pass.e.counts[0] = pass.rows;
    hold(parts, pass.e.held);
    // A piece of a prompt takes 3 to 5 ms a row. In parts of about 16 rows' time it can be stopped within two of them. CORE_CUTS=1: in one
    if (pass.wanted < pass.rows && pass.rows > 2*ROWS && !engine.stamps && !engine.trace && !watch) {
        static const int most_cuts = getenv("CORE_CUTS") ? atoi(getenv("CORE_CUTS")) : 16;
        pass.cuts = std::max(1, std::min(most_cuts, pass.rows/ROWS));
    }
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
    if (pass->chain) pass->finish();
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
    for (size_t i = 0; i < chats.size(); ++i) { parts.push_back({chats[i], nullptr, each, true}); guests.guests[i] = {int(i)*each, each, tokens[i], 0, true}; }
    std::vector<id<MTLResource>> held;
    hold(parts, held);
    if (!engine.trace) [e.enc useResources:held.data() count:held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    pass.e.held.insert(pass.e.held.end(), held.begin(), held.end());
    encode(pass, parts, guests);
    e = pass.e;
}
void Model::count(const std::vector<Part> & parts) { for (const auto & p : parts) { p.chat->turn ^= 1; p.chat->stored += p.count; p.chat->kept = p.open ? p.count : 0; } }
const float * Model::repeat(const std::vector<Part> & parts) { send(parts, 0); return wait(); }
const float * Model::check(const std::vector<Part> & parts) {
    const float * s = repeat(parts);
    count(parts);
    return s;
}
void Model::start(Chat & chat, const int32_t * ids, int count, Follow follow, int guesses) {
    need(reading.empty(), "a piece of a prompt is still under way");
    need(count > 0 && count <= piece(count, chat.stored), "number of tokens in a piece");
    need(chat.stored + count <= chat.room, "no room in the chat for this prompt");
    need(!guesses || (can_guess() && guesses > 0 && guesses < std::min(count, ROWS)), "number of guesses");
    guessed = guesses;
    if (count >= long_from(chat.stored)) { tokens.assign(ids, ids + count); ids = tokens.data(); later = std::move(follow); }
    else send({{&chat, ids, count, false}}, 1 + guesses, follow);
    reading = {{&chat, ids, count, false}};
}
const float * Model::finish(const Stop & stop) {
    need(!reading.empty(), "no piece of a prompt is under way");
    const auto parts = std::move(reading);
    reading.clear();
    bool wanted = true;
    const float * s = nullptr;
    if (going) {
        wanted = going->finish(stop);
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
    for (int at = 0, n; at < all; at += n) { n = piece(all - at, chat.stored); start(chat, ids + at, n); s = finish(); }
    return s;
}
void Model::behind(Chat & chat, int first, int rows, const std::map<int, Span> & streams, const Follow & follow) {
    need(rows > 0 && !going, "rows behind a piece");
    id<MTLBuffer> b = [engine.chip.device newBufferWithLength:1024 + size_t(rows)*sizeof(Line) options:MTLResourceStorageModeShared];
    auto * c = (Check *) b.contents;
    c[0] = Check{uint32_t(rows), uint32_t(chat.stored + first), uint32_t(chat.stored + first), 0, 0, 0, 0, 0};
    c[1] = c[0];
    auto * line = (Line *) ((char *) b.contents + 1024);
    for (int r = 0; r < rows; ++r) line[r] = {0, uint32_t(r), uint32_t(std::max(0, r - 1)), ~0u};
    Places guests;
    guests.lines = {b, 1024};
    guests.guests[0] = {0, rows, chat.stored + first + rows, 0};
    Pass pass{*this, {}, rows, rows, now(), nil, {}};
    pass.e.engine = &engine; pass.e.checks = {b, 0}; pass.e.counts[0] = pass.e.counts[1] = rows;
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
        for (int rows = 1, from = 1; rows <= PIECE; ++rows) {
            if (rows < PIECE && c->at[rows + 1] == c->at[rows]) continue;
            if (c->at[rows]) line += "  " + std::to_string(from) + "-" + std::to_string(rows) + " " + c->at[rows]->name;
            from = rows + 1;
        }
        if (c->at[8]) for (const auto & [name, order] : c->at[8]->orders) line += "  (" + name + ": " + order + ")";
        if (std::find(seen.begin(), seen.end(), line) == seen.end()) seen.push_back(line);
    }
    for (const auto & line : seen) printf("  %s\n", line.c_str());
}

}  // namespace core
