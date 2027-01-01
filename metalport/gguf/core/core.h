// Our own engine: what a kernel gets, what it has to leave, and how it is registered. This file and qwen4.h are the whole interface. Here is
// what any model needs, in qwen4.h are Qwen4's sizes, places and states.
//
// A part is a few steps (dispatches). Each part can have several ways to calculate it. The engine takes the first way in the list that fits
// the chip, the layer, the number of rows and the mode, so a better kernel is added in front and the plain one stays behind it as the fallback.
//
// The rules
//  1. Waits: when a part starts, everything before it is finished. Inside a part the part waits by itself. After its last step it does not
//     wait, the engine does.
//  2. Rows: rows lie behind each other at a fixed distance, whatever their number is. There is always room for ROWS rows, so a kernel may
//     calculate rows that nobody asked for, and may write them. The number is in buffer 0, and fixed when a kernel is compiled as
//     `rows`: the engine makes one pipeline for each number. core.metal declares both `rows` and Check in front of every kernel file.
//  3. Numbers of a check that the chip may have to choose itself (`kept`) are read from buffer 0 in the kernel, never by the processor.
//     A check can be repeated: it never changes what the check before left (place 1 - turn). Only when it is done does the engine swap.
//  4. Every weight has one order in memory for all ways that are used on one chip. A way names the order it needs; the loader makes it once.
//  5. exact: the same bits as llama.cpp's own kernel for the same number of rows (same order of adding up, same precision). Anything else is
//     fast only. Joined steps, the order of weights and the plan of the memory may not change a bit by themselves.
#pragma once
#import <Metal/Metal.h>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

namespace core {

// Buffer 0 of every kernel (core.metal has the same struct).
struct Check {
    uint32_t rows;          // rows of this check
    uint32_t stored;        // valid tokens before its first row
    uint32_t first;         // position of its first row (the same as `stored` for text)
    uint32_t kept;          // rows of the check before that were accepted. 0 is allowed, and so is a check after a prompt
    uint32_t turn;          // 0 or 1: this check writes its state and its open rows there. Those of the check before lie in 1 - turn
    uint32_t open;          // 1: this check's rows can still be taken back, so they stay out of the state. 0 (a prompt): they go into the state
    uint32_t spare[2];
};

struct Span { id<MTLBuffer> buffer = nil; size_t at = 0; Span operator+(size_t n) const { return {buffer, at + n}; } };

struct Tensor { Span data; std::string type; int64_t ne[3] = {1, 1, 1}; std::string order = "file"; };

struct Layer;            // these two belong to the model
struct Places;

struct Chip { id<MTLDevice> device = nil; bool unit = false, matrices = false; int family = 0, cores = 0, threadgroup = 0; bool shared_cache = false; };       // unit: the matrix unit of an M5

// The encoder. Steps without a wait between them may run at the same time.
struct Encoder {
    // Buffers: 0 is the Check, 1 to n the spans in this order, 30 the bytes.
    void step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes = nullptr, size_t size = 0);
    void step(const char * name, const char * function, std::initializer_list<Span> spans, int groups, int threads) { step(name, function, spans, MTLSizeMake(groups, 1, 1), MTLSizeMake(threads, 1, 1)); }
    template<class A> void step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const A & a) {
        static_assert(!std::is_pointer_v<A>);
        step(name, function, spans, groups, threads, &a, sizeof(a));
    }
    void wait();            // every later step sees everything written before

    // the engine's own
    struct Engine * engine = nullptr; id<MTLComputeCommandEncoder> enc = nil; int steps = 0, waits = 0; bool open = false;
};

struct Way {
    const char * part;                          // the model's name for it, for example "mix"
    const char * name;                          // "delta.three". CORE_NO=delta.three,mix.two turns ways off, CORE_ONLY=delta.plain keeps only these of a part
    bool exact;
    int from, to;                               // numbers of rows it can do
    bool input16;                               // wants the part's input in FP16
    std::map<std::string, std::string> orders;  // weight -> order it needs, "file" if it is not named
    std::vector<std::string> functions;         // its kernels. If one does not compile on this macOS, the way is left out
    std::function<bool(const Chip &, const Layer &)> fits;
    std::function<void(Encoder &, const Layer &, const Places &, int rows)> encode;
    double error;                               // largest allowed error against llama.cpp's values in the part's test, relative to the length of a row. 0 if exact
    int tokens = 1 << 30;                       // largest number of stored tokens and rows together it can do
};
std::vector<Way> & ways();                      // in the order in which they are tried
struct Register { Register(Way w) { ways().push_back(std::move(w)); } };

// An order of a weight in memory: the same numbers at other places, made by the processor while loading. `file` are the weight's bytes as they
// are in the file. `back` makes the file's bytes again, for the test that nothing is lost.
struct Order {
    const char * name;
    std::function<size_t(const Tensor &)> bytes;
    std::function<void(const Chip &, const Tensor &, const uint8_t * file, uint8_t * to)> make, back;
};
std::vector<Order> & orders();

}  // namespace core
