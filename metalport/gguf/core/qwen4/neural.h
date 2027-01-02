// The input product of Qwen4's delta nets, and the q of its attention, on the Neural Engine, while the GPU works on another piece of the prompt (long.mm). Fast mode: INT8 weights with one step for each output, inputs of 15 bits with one step for each token.
#pragma once
#include <vector>
#include "../engine.h"
#include "../lanes.h"
#include "../units.h"
#include <array>
#include <atomic>

namespace core { struct Model; }
namespace qwen4 {

class Neural {
public:
    static constexpr int INPUTS = 2048, OUTPUTS = 12288, SETS = 2;      // SETS: pieces of a prompt that can have a product under way
    // weights: by layer, null where there is none. They have to be loaded before `prepare`, which loads the models from the engine's folder in the background
    Neural(core::Engine & engine, std::vector<const core::Tensor *> weights);
    ~Neural();
    Neural(const Neural &) = delete;
    static bool fits(const core::Chip & chip, const core::Tensor & weight);
    void prepare();                 // once, when all weights are there
    void settle();                  // for tests: until works() says how it is
    bool works() const { return done && good && rest.over(); }
    bool has(int layer) const { return works() && weights[size_t(layer)]; }
    int most() const { return works() ? models.back().rows : 0; }       // tokens of a product
    std::vector<int> all() const { std::vector<int> v; if (works()) for (const auto & m : models) v.push_back(m.rows); return v; }
    // Before each prompt, with the sizes of its pieces. False: the GPU has to read it alone, because the models aren't there (yet), or the Mac is short of memory. Then nothing was changed
    bool begin(const std::vector<int> & pieces);
    void end();                     // after it. The shared memory goes `keep` seconds later, or at once if the Mac is short of memory
    void wake();                    // behind begin: a product for nobody, into the last set: after a rest the first one may take longer
    // 1. in a submission of the GPU: weights and inputs for the unit. x: [rows][INPUTS] FP16
    void open(core::Encoder & e, int set, int layer, core::Span x, int rows);
    // 2. behind the signal of that submission. What needs the product waits until the count of `lane` has reached the result
    uint64_t start(int set, id<MTLSharedEvent> gate, uint64_t after);
    // 3. out: [rows][outputs of this layer] FP32. The GPU gets two ways encoded, adding the sums and its own product from the same x, and the lane says which of them has any groups. So x has to stay as it is until then
    void add(core::Encoder & e, int set, core::Span out);
    core::Lane lane;
    // If a product fails twice, the GPU calculates it and all that follow until `end`. Then works() is false for ten minutes
    bool failed() const { return broken; }
    std::atomic<int> products{0}, repeated{0}, replaced{0};         // replaced: given to the GPU
    std::function<bool(int product, int attempt)> spoil;            // for tests: true lets an attempt fail
    std::atomic<int> wrong{0};                                      // for tests: 1 lets the GPU take both ways of a product, 2 neither
    std::atomic<bool> idle{false};                                  // for measurements: the jobs do nothing, and what comes out means nothing
    std::atomic<bool> tight{false};                                 // the system has said that memory is short. For tests, too
    size_t bytes() const;                                           // of the shared memory now
    double keep = 10;
private:
    struct Model { core::Neural model; int rows; };                 // rows: most tokens
    struct Set { core::Shared weights; std::map<int, core::Shared> codes, sums; core::Span steps, groups, x; const Model * model = nullptr; int layer = 0, rows = 0; };
    void drop();
    const Model & model_for(int rows) const;                        // the smallest that is large enough
    core::Engine & engine;
    std::vector<const core::Tensor *> weights;
    std::vector<Model> models;      // from small to large
    std::array<Set, SETS> sets;
    core::Span scales;              // [layer][OUTPUTS] the INT8 step of each output's weights
    template<class F> void alone(const core::Tensor & w, int rows, F f) const;       // the steps of the GPU's own product: f(kernel, first row, groups)
    std::atomic<bool> done{false}, good{false}, broken{false};
    core::Rest rest;
    std::thread loader;
    mutable std::mutex lock;        // who has the shared memory: a prompt, or the one that drops it
    bool busy = false;
    uint64_t prompts = 0;
    std::shared_ptr<int> alive = std::make_shared<int>(0);          // for what runs later: gone if this is
    dispatch_queue_t later = nil;
    dispatch_source_t pressure = nil;
};

// One submission of a piece: when the GPU had it, what it had waited for, and that product's time on the Neural Engine. Seconds, one clock
struct Segment { int piece; double from, to, job_from = 0, job_to = 0, asked = 0; bool waits = false; };      // asked: when the GPU was through with what the product needs
// For tests and measurements, of Exp::read_together in qwen4.mm
struct Trial {
    bool off = false;       // the pieces one after the other, as without models
    bool gpu = false;       // two pieces in turns, but all products by the GPU: has to give the same bits as `off`
    bool no_q = false;      // the attention's q stays on the GPU
    int widest = 0;         // most tokens of a piece. 0: as many as there is room for
    std::vector<int> pieces;// this division of the prompt
    std::vector<Segment> * segments = nullptr;      // the times of each call are added here, in the GPU's order
};
inline Trial trial;
Neural * neural_of(core::Model & model);    // null: this Mac or this file can't do it

}  // namespace qwen4
