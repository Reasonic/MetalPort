// The engine's own parts: the chip with its kernels, and the model's file. Kernels need core.h and the model's header only.
#pragma once
#include "core.h"
#include "resident.h"
#include <algorithm>
#include <atomic>
#include <future>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace core {

struct Failure : std::runtime_error { using std::runtime_error::runtime_error; };
inline bool fail_throws = false;        // for engine_c.mm. Otherwise a program ends with the message and 1
[[noreturn]] void fail(const char * format, ...);
inline void need(bool ok, const char * what) { if (!ok) fail("%s", what); }

// Every .metal file of the folders, and of the folders in them except `tests`, is compiled on its own, with core.metal in front, so names only clash
// between kernels. `#include "x"` takes a file of the first folder.
extern bool strict;             // set by test programs (validation/gguf/core/strict.mm): a kernel file that doesn't compile is an error. Without it the engine says so and takes another way
struct Engine {
    Chip chip;
    id<MTLCommandQueue> queue = nil;
    id<MTLFence> fence = nil;   // every encoder waits for it at its start and updates it at its end, as our buffers are untracked: submissions then run one after the other
    bool trace = false;     // CORE_TRACE: every step alone in its own command buffer, with its time. Nothing overlaps then
    id<MTLCounterSampleBuffer> stamps = nil;    // CORE_PARTS: the time of every part inside the one submission. Each part has its own encoder then

    explicit Engine(const std::vector<std::string> & folders);
    bool has(const Way & way) const;
    ~Engine();
    Engine(const Engine &) = delete;
    id<MTLComputePipelineState> pipeline(std::string_view function, int rows);

    // Kernels are made before somebody waits for them: on all cores in the background, in the order in which they are wanted. Whoever needs one that isn't there yet makes it himself,
    // or waits for that one alone (CORE_PREPARE=0: always himself). `walk` finds them: while f encodes, every step is only written down, and nothing reaches the GPU.
    using Need = std::pair<std::string, int>;       // function and rows
    template<class F> void walk(F f) { walking = true; try { f(); } catch (...) { walking = false; throw; } walking = false; prepare({}); }
    void prepare(const std::vector<Need> & more);   // these too
    void wait();                                    // until all of them are there
    void sure();                                    // the same, and it's an error if one of them can't be made on this chip. Otherwise that would only show in the middle of an answer
    bool walking = false;
    void note(const char * function, int rows, size_t threads = 0) { if (seen.insert({function, rows}).second) wanted.push_back({function, rows}); auto & most = in_group[{function, rows}]; most = std::max(most, threads); }
    int prepared = 0, late = 0;                     // how many it prepared, and how many were needed that nobody had prepared

    // A chip with a matrix unit first calculates known numbers, as our kernels would otherwise give wrong answers without an error on a chip or system that spreads its matrices differently (unit_check.h). It does that in
    // the background from the start on, and no kernel is given out before the result is right. CORE_UNIT_CHECK, for tests: 1 checks any chip, 2 loads the numbers wrong,
    // 3 and 4 load each number where the unit says, which is right on any chip, but the first try doesn't run, or neither does
    void certain();                                 // it's an error if the result is wrong
    std::future<std::string> checking;
    std::string unfit;
    double checked = 0, waited = 0;                 // ms that the check took, and that somebody had to wait for it

    id<MTLBuffer> room(size_t bytes);               // shared memory, filled with 0
    void enough(size_t bytes) const;                // an error if so many more surely don't fit: more than the graphics chip may use, or more than the other programs can make room for
    size_t later = 0;                               // bytes that another model will need after this one
    std::string notes;                              // what is missing here, though the engine works without it: kernel files that don't compile, ways without kernels
    void report(int checks);                        // times by name, for each check

    std::string models;                             // CORE_MODELS: folder of the Core ML models for long prompts. Empty: without the Neural Engine

    std::unique_ptr<Resident> ready;                // all weights, kept ready for the GPU while there is work

    struct Coming { Need need; std::once_flag once; id<MTLComputePipelineState> state = nil; std::string error; };
    std::set<Need> seen;
    std::map<Need, size_t> in_group;                // most threads of a group that were asked for
    std::vector<Need> wanted;
    std::map<Need, std::shared_ptr<Coming>> coming;
    dispatch_group_t makers = dispatch_group_create();
    std::atomic<bool> over{false};
    void make(Coming & c);

    std::vector<id<MTLLibrary>> libraries;
    std::unordered_map<std::string, size_t> where;  // function -> library
    std::map<int, std::unordered_map<std::string, id<MTLComputePipelineState>>> made;       // by the number of rows
    std::map<std::string, std::pair<double, int>> times;
};

// A GGUF file: where each tensor lies, and its bytes read past the system's cache, so that a model never lies in memory twice.
struct File {
    struct Place { std::string type; int64_t ne[3]; size_t at, bytes; int part = 0; };      // part: which file, if the model is split into several
    std::map<std::string, Place> tensors;
    std::map<std::string, double> numbers;          // the plain numbers among its keys
    std::map<std::string, std::string> texts;
    std::map<std::string, std::vector<double>> lists;       // the short lists of numbers

    explicit File(const std::string & path);
    ~File();
    void read(const Place & place, void * to) const;
    void row(const Place & place, int64_t number, float * to) const;        // one row, as numbers. Through the cache: for the embedding
    std::vector<int> direct, cached;                // by part
private:
    void open(const std::string & path);            // one part
};
size_t row_bytes(const std::string & type, int64_t values);

// Faults for tests, which don't come by themselves. CORE_FAULT=rows: the n-gram rows of a piece can't be read. copy, first, round: the chip stops the copies in front of a round, the first guesses of an answer, a round
// product: the Neural Engine fails twice at the first product of every call
inline bool fault(const char * name) { const char * f = getenv("CORE_FAULT"); return f && !strcmp(f, name); }
inline bool spoiled(id<MTLCommandBuffer> b, const char * name) { return b && (b.status == MTLCommandBufferStatusError || fault(name)); }
inline const char * reason(id<MTLCommandBuffer> b) { return b.error ? b.error.localizedDescription.UTF8String : "a test wants it"; }

}  // namespace core
