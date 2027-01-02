#include "neural.h"
#include "../plain.h"
#include "piece.h"

namespace qwen4 {
using namespace core;
struct Hand { int32_t inputs = Neural::INPUTS, outputs = Neural::OUTPUTS, wide = Neural::OUTPUTS; };
static Hand hand_of(const Tensor & w) { return {Neural::INPUTS, Neural::OUTPUTS, int32_t(w.ne[1])}; }
static const MTLSize EIGHT = {256, 1, 1};
// What the lane writes before it signals: groups for the GPU's two ways. Those of the one that isn't needed are 0
struct Groups { uint32_t add[3], product[2][3]; };
template<class F> void Neural::alone(const Tensor & w, int rows, F f) const {
    const bool q = w.type == "Q8_0";            // as in attention.mm and delta_piece.mm
    const std::string name = q ? "attention_piece_q_" : product_name(w.type, false);
    in_tiles(rows, 8, [&](int n, int first, int tiles) { f(name + std::to_string(n), first, groups(w.ne[1]/(q ? 16 : outputs_at_once(w.type, false)), tiles)); });
}

bool Neural::fits(const Chip & chip, const Tensor & w) { return chip.matrices && !chip.unit && (w.type == "Q5_K" || w.type == "Q8_0") && w.order == "file" && w.ne[0] == INPUTS && w.ne[1] <= OUTPUTS && w.ne[1]%256 == 0; }

Neural::Neural(Engine & engine, std::vector<const Tensor *> weights) : lane(engine.chip.device), engine(engine), weights(std::move(weights)) {
    if (const char * v = getenv("CORE_NEURAL_KEEP")) keep = atof(v);
    later = dispatch_queue_create("qwen4.neural", DISPATCH_QUEUE_SERIAL_WITH_AUTORELEASE_POOL);
    pressure = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, later);
    __weak dispatch_source_t source = pressure;
    dispatch_source_set_event_handler(pressure, ^{
        dispatch_source_t s = source;
        if (!s) return;
        tight = dispatch_source_get_data(s) != DISPATCH_MEMORYPRESSURE_NORMAL;
        if (tight) drop();
    });
    dispatch_resume(pressure);
    engine.prepare({{"neural_scales", 1}, {"neural_scales_q8", 1}, {"neural_open", 1}, {"neural_open_q8", 1}, {"neural_inputs", 1}, {"neural_add", 1}});
}
Neural::~Neural() {
    dispatch_source_cancel(pressure);
    dispatch_sync(later, ^{ alive = nullptr; });            // whatever runs there later finds nothing to do
    settle();
    lane.finish();
}
void Neural::settle() { if (loader.joinable()) loader.join(); }
void Neural::prepare() {
    // not a kernel that the loader makes: the engine's list of pipelines belongs to the thread that encodes
    id<MTLComputePipelineState> step = engine.pipeline("neural_scales", 1), step8 = engine.pipeline("neural_scales_q8", 1);
    loader = std::thread([this, step, step8] { @autoreleasepool {
        for (const int rows : {256, 320, 384, 512, 640, 768, 1024}) {
            Model m;
            if (!m.model.load(engine.models + "/read" + std::to_string(2*rows) + "-" + std::to_string(INPUTS) + "x" + std::to_string(OUTPUTS) + ".mlmodelc")) continue;
            if (m.model.K != INPUTS || m.model.M != OUTPUTS || m.model.whole != OUTPUTS || m.model.N != 2*rows) { fprintf(stderr, "a model of the Neural Engine has another size than its name says: read%d\n", 2*rows); continue; }
            m.rows = rows;
            models.push_back(m);
        }
        if (!models.empty()) {
            // The steps of all weights, in a queue of its own: it only reads what nobody writes
            scales.buffer = [engine.chip.device newBufferWithLength:this->weights.size()*OUTPUTS*4 options:MTLResourceStorageModeShared];
            id<MTLCommandQueue> queue = [engine.chip.device newCommandQueue];
            id<MTLCommandBuffer> b = [queue commandBuffer];
            id<MTLComputeCommandEncoder> c = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (size_t i = 0; scales.buffer && i < this->weights.size(); ++i) if (const Tensor * w = this->weights[i]) {
                const Hand hand = hand_of(*w);
                [c setComputePipelineState:w->type == "Q8_0" ? step8 : step];
                [c setBuffer:w->data.buffer offset:w->data.at atIndex:1];
                [c setBuffer:scales.buffer offset:i*OUTPUTS*4 atIndex:2];
                [c setBytes:&hand length:sizeof(hand) atIndex:30];
                [c dispatchThreadgroups:MTLSizeMake(size_t(w->ne[1])/8, 1, 1) threadsPerThreadgroup:EIGHT];
            }
            [c endEncoding]; [b commit]; [b waitUntilCompleted];
            good = scales.buffer && !b.error;
        }
        done = true;
    } });
}

const Neural::Model & Neural::model_for(int rows) const {
    for (const auto & m : models) if (m.rows >= rows) return m;
    fail("a product of %d tokens for the Neural Engine", rows);
}
bool Neural::begin(const std::vector<int> & pieces) {
    std::lock_guard hold(lock);
    need(!busy, "the Neural Engine has another prompt");
    if (!works() || tight || pieces.empty() || *std::max_element(pieces.begin(), pieces.end()) > most()) return false;
    std::set<int> used;             // only these sizes get memory
    for (const int n : pieces) used.insert(model_for(n).rows);
    id<MTLDevice> device = engine.chip.device;
    bool all = true;
    for (auto & s : sets) {
        if (!s.weights) s.weights = Shared::make(device, OUTPUTS, INPUTS, true);
        if (!s.steps.buffer) s.steps.buffer = [device newBufferWithLength:size_t(most())*4 options:MTLResourceStorageModeShared];
        if (!s.groups.buffer) s.groups.buffer = [device newBufferWithLength:sizeof(Groups) options:MTLResourceStorageModeShared];
        all = all && s.weights && s.steps.buffer && s.groups.buffer;
        for (auto * list : {&s.codes, &s.sums}) for (auto i = list->begin(); i != list->end();) i = used.count(i->first) ? std::next(i) : list->erase(i);
        for (const int rows : used) {
            auto & codes = s.codes[rows]; auto & sums = s.sums[rows];
            if (!codes) codes = Shared::make(device, 2*rows, INPUTS, true);
            if (!sums) sums = Shared::make(device, 2*rows, OUTPUTS, false);
            all = all && codes && sums;
        }
    }
    if (!all) { for (auto & s : sets) s = {}; return false; }
    busy = true; ++prompts;
    products = repeated = replaced = 0;
    broken = false; rest.end();
    lane.forget();
    return true;
}
void Neural::end() {
    lane.finish();
    if (broken) {
        fprintf(stderr, "the Neural Engine failed twice at a product. The GPU has calculated the rest of this part of the prompt, and reads alone for the next ten minutes\n");
        rest.begin();
    }
    uint64_t now;
    { std::lock_guard hold(lock); busy = false; now = prompts; }
    if (tight) return drop();
    std::weak_ptr<int> here = alive;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, int64_t(keep*1e9)), later, ^{
        if (here.expired()) return;
        { std::lock_guard hold(lock); if (prompts != now) return; }
        drop();
    });
}
void Neural::drop() { std::lock_guard hold(lock); if (!busy) for (auto & s : sets) s = {}; }
size_t Neural::bytes() const {
    std::lock_guard hold(lock);
    size_t all = 0;
    for (const auto & s : sets) {
        if (s.weights) all += size_t(OUTPUTS)*INPUTS;
        for (const auto & [rows, c] : s.codes) if (c) all += size_t(2*rows)*INPUTS;
        for (const auto & [rows, c] : s.sums) if (c) all += size_t(2*rows)*OUTPUTS*2;
    }
    return all;
}

void Neural::wake() {
    Set * s = &sets.back();
    const Model * m = &model_for(s->codes.begin()->first);
    lane.add(lane.count, 0, "wake", [=] { m->model.run(s->codes.at(m->rows), s->weights, s->sums.at(m->rows)); });
}
void Neural::open(Encoder & e, int set, int layer, Span x, int rows) {
    auto & s = sets.at(size_t(set));
    const Tensor * w = weights.at(size_t(layer));
    need(w && rows > 0 && rows <= most(), "a product for the Neural Engine");
    s.layer = layer; s.rows = rows; s.x = x;
    s.model = &model_for(rows);
    const int known = e.rows, round = e.round;
    e.rows = e.round = 1;           // one pipeline for all lengths
    e.step("neural.weights", w->type == "Q8_0" ? "neural_open_q8" : "neural_open", {w->data, scales + size_t(layer)*OUTPUTS*4, s.weights.span}, groups(int(w->ne[1])/8), EIGHT, hand_of(*w));
    e.step("neural.inputs", "neural_inputs", {x, s.codes.at(s.model->rows).span, s.steps}, groups(rows), LANES, Hand{});
    e.rows = known; e.round = round;
}
uint64_t Neural::start(int set, id<MTLSharedEvent> gate, uint64_t after) {
    Set * s = &sets.at(size_t(set));
    const Model * m = s->model;
    const int rows = s->rows;
    const Tensor & w = *weights.at(size_t(s->layer));
    Groups sum{{uint32_t(w.ne[1]/256), uint32_t(rows), 1}, {{0, 1, 1}, {0, 1, 1}}}, own{{0, 1, 1}, {{0, 1, 1}, {0, 1, 1}}};
    int steps = 0;
    alone(w, rows, [&](const std::string &, int, MTLSize g) { auto & to = own.product[steps++]; to[0] = uint32_t(g.width); to[1] = uint32_t(g.height); });
    return lane.add(gate, after, "layer " + std::to_string(s->layer) + ", piece " + std::to_string(set), [=, this] {
        const int product = products++;
        auto * to = (Groups *) s->groups.buffer.contents;
        *to = sum;
        if (wrong) { if (wrong == 1) memcpy(to->product, own.product, sizeof(own.product)); else to->add[0] = 0; }
        if (idle) return;
        const auto & codes = s->codes.at(m->rows); const auto & sums = s->sums.at(m->rows);
        for (int attempt = 0; attempt < 2 && !broken; ++attempt) {
            if (attempt) ++repeated;
            if (!(spoil && spoil(product, attempt)) && !(!product && fault("product")) && m->model.run(codes, s->weights, sums)) return;
        }
        broken = true;
        ++replaced;
        *to = own;
    });
}
void Neural::add(Encoder & e, int set, Span out) {
    auto & s = sets.at(size_t(set));
    const Tensor & w = *weights.at(size_t(s.layer));
    const int known = e.rows, round = e.round;
    e.rows = e.round = 1;
    e.step("neural.sums", "neural_add", {s.steps, scales + size_t(s.layer)*OUTPUTS*4, s.sums.at(s.model->rows).span, out}, s.groups, LANES, hand_of(w));
    e.rows = s.rows; e.round = WIDEST;          // the kernels that the block would take
    int step = 0;
    alone(w, s.rows, [&](const std::string & kernel, int first, MTLSize) {
        const Span groups = s.groups + offsetof(Groups, product) + size_t(step++)*12, x = s.x + size_t(first)*INPUTS*2, to = out + size_t(first)*size_t(w.ne[1])*4;
        if (w.type == "Q8_0") e.step("attention.q", kernel.c_str(), {w.data, x, to}, groups, EIGHT);
        else e.step("delta.input", kernel.c_str(), {w.data, x, to}, groups, EIGHT, piece_numbers(w, INPUTS, int(w.ne[1])));
    });
    e.rows = known; e.round = round;
}

}  // namespace qwen4
