// Our own engine: what a kernel gets, what it has to leave, and how it is registered. Nothing here knows a model. A model is one header (its
// sizes, places and what a chat keeps, for example muse.h) and one file on top of this.
//
// A check is a list of parts, each a few steps (dispatches). Each part can have several ways to calculate it. The engine takes the first way in
// the list that fits the chip, the layer, the number of rows and the mode, so a better kernel is added in front and the plain one stays behind it
// as the fallback.
//
// The rules
//  1. Waits: when a part starts, everything before it is finished. Inside a part the part waits by itself. After its last step it does not
//     wait, the engine does.
//  2. Rows: rows lie behind each other at a fixed distance, whatever their number is. There is always room for the next multiple of 32 (ROWS in a
//     check: 16), so a kernel may calculate rows that nobody asked for, and may write them. The number is in buffer 0, and fixed when a kernel is
//     compiled as `rows`: the engine makes one pipeline for each number. core.metal declares both `rows` and Check in front of every kernel file.
//  3. Chats: a check can have rows of several chats, each chat's rows behind each other. Only attention and states care. They loop over the
//     guests and call Encoder::chat(i) first: then buffer 0 and `rows` are those of that chat alone. Nothing about a chat lives in the engine.
//  4. Numbers of a check that the chip may have to choose itself (`kept`, `stored`, `first`) are read from buffer 0 in the kernel.
//     A check can be repeated: it never changes what the check before left. Only when it is done does it count.
//  5. Every weight has one order in memory for all ways that are used on one chip. A way names the order it needs; the loader makes it once.
//  6. exact: the same bits as llama.cpp's own kernel for the same number of rows (same order of adding up, same precision). Anything else is
//     fast only. Joined steps, the order of weights and the plan of the memory may not change a bit by themselves.
#pragma once
#import <Metal/Metal.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace core {

constexpr int ROWS = 16, CHATS = 8;     // most rows of a check, and chats among them
constexpr int PIECE = 256;              // most rows of a piece of a prompt. It goes through the same parts, with other ways
constexpr int WIDEST = 1024;            // the same for a model whose ways can do more (Qwen4). How long a piece really gets, Model::most says
constexpr int BLOCK = 256;              // tokens of a block of a chat's memory

// Buffer 0 of every kernel (core.metal has the same struct). Of the whole check, which only has `rows` and `open`, or after Encoder::chat(i) of
// that chat's rows.
struct Check {
    uint32_t rows;          // rows of this check, or of the chat in it
    uint32_t stored;        // the chat's valid tokens before its first row
    uint32_t first;         // position of its first row (the same as `stored` for text)
    uint32_t kept;          // rows of the chat's check before that were accepted. 0 is allowed, and so is a check after a prompt
    uint32_t turn;          // 0 or 1: for states with two places. This check writes place `turn`, the check before left its own in 1 - turn
    uint32_t open;          // 1: these rows can still be taken back, so they stay out of a state. 0 (a prompt): they go into it
    uint32_t row;           // where the chat's rows begin among the rows of the check
    uint32_t spare;
};
// A row of a check. Usually the rows are a chain: depth is the row's number in its chat and it sees all rows before it. Guesses can also be a tree.
struct Line {
    uint32_t token;
    uint32_t depth;         // its position is first + depth. Its keys and values still go to place stored + row
    uint32_t parent;        // the row it continues, or its own number
    uint32_t sees;          // bit i: it sees row i of its chat in this check (itself too). All stored tokens it sees anyway
};
struct Guest { int row = 0, rows = 0, tokens = 0, turn = 0; bool tree = false; };   // a chat in a check, as far as known when encoding. tokens: stored ones and these rows, at most

struct Span { id<MTLBuffer> buffer = nil; size_t at = 0; Span operator+(size_t n) const { return {buffer, at + n}; } };

struct Tensor { Span data; std::string type; int64_t ne[3] = {1, 1, 1}; std::string order = "file"; };       // type: "F32", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"

// A model derives its own two from these.
struct Layer {
    int number = 0;                             // -1: what comes after the last layer
    std::map<std::string, Tensor> weights;      // by the name in the file without "blk.N." and ".weight": "ffn_gate"
    const Tensor & operator[](const char * name) const { return weights.at(name); }
};
struct Places {
    Span scratch;           // SCRATCH bytes for the part alone, four times that for a piece of a prompt and eight times for more than 512 rows. Its content is lost when the part ends
    Span lines;             // Line [ROWS], of all chats. Attention needs them only for a tree: for a chain the numbers in Check say the same
    Guest guests[CHATS];
    int chats = 1;
    static constexpr size_t SCRATCH = 16 << 20;
};

struct Chip { id<MTLDevice> device = nil; bool unit = false, matrices = false; int family = 0, cores = 0, threadgroup = 0; };      // unit: the matrix unit of an M5

// The encoder. Steps without a wait between them may run at the same time.
struct Encoder {
    // Buffers: 0 is the Check, 1 to n the spans in this order, 30 the bytes.
    void step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes = nullptr, size_t size = 0);
    void step(const char * name, const char * function, std::initializer_list<Span> spans, int groups, int threads) { step(name, function, spans, MTLSizeMake(size_t(groups), 1, 1), MTLSizeMake(size_t(threads), 1, 1)); }
    template<class A> void step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const A & a) {
        static_assert(!std::is_pointer_v<A>);
        step(name, function, spans, groups, threads, &a, sizeof(a));
    }
    // groups: three uint that an earlier step has written and that were waited for. Where a gate could leave out the earlier step it's an error
    void step(const char * name, const char * function, std::initializer_list<Span> spans, Span groups, MTLSize threads, const void * bytes = nullptr, size_t size = 0);
    template<class A> void step(const char * name, const char * function, std::initializer_list<Span> spans, Span groups, MTLSize threads, const A & a) {
        static_assert(!std::is_pointer_v<A>);
        step(name, function, spans, groups, threads, &a, sizeof(a));
    }
    void wait();            // every later step sees everything written before
    void chat(int i);       // buffer 0 and `rows` of the next steps: those of guest i, or of the whole check with -1. A part starts with the whole check

    // Steps that the chip itself may leave out. While `gate` is set, a step writes its groups into `wanted` and runs with those at the same place in `real`, three numbers
    // each. An earlier step of the same submission has to fill `real`: with the same numbers, or with zeros. Steps after `most` run in any case.
    // whose: if it's there, every step also says here whose it is, 1 + i for guest i alone (see chat), 0 for the whole check. Then all steps need a place
    struct Gate { Span wanted, real, whose; int most = 0, count = 0; };
    Gate * gate = nullptr;
    std::function<void(Encoder &)> pause;       // in a round of a model that asks the processor (Model::asks): the chip waits here for the answer. Not set while the processor has answered before

    // the engine's own
    struct Engine * engine = nullptr;
    id<MTLComputeCommandEncoder> enc = nil;
    Span checks, check;                         // all Checks: the whole one, then one for each guest. And the one in use
    int counts[CHATS + 1] = {}, rows = 0, round = 1, steps = 0, waits = 0, guest = -1;
    bool open = false, bound = false;
    std::vector<id<MTLResource>> held;          // what kernels reach through addresses
    void dispatch(const char * name, const char * function, std::initializer_list<Span> spans, const MTLSize * groups, Span found, MTLSize threads, const void * bytes, size_t size);      // behind both forms of step
};

struct Way {
    using Encode = std::function<void(Encoder &, const Layer &, const Places &, int rows)>;
    const char * part;                          // the model's name for it: "muse.feed"
    const char * name;                          // "muse.feed.two". "muse.feed.plain" is always tried last. CORE_NO=muse.feed.two,muse.join.one turns ways off,
                                                // CORE_ONLY=muse.feed.plain keeps only these of a part
    bool exact;
    int from, to;                               // numbers of rows it can do
    bool input16;                               // wants the part's input in FP16. Qwen4: a way for more than ROWS rows then reads nothing else
    std::map<std::string, std::string> orders;  // weight -> order it needs, "file" if it is not named
    std::vector<std::string> functions;         // its kernels. If one does not compile on this macOS, the way is left out
    std::function<bool(const Chip &, const Layer &)> fits;
    Encode encode;                              // made with steps() of the model's header
    double error;                               // largest allowed error against llama.cpp's values in the part's test, relative to the length of a row. 0 if exact
    int tokens = 1 << 30;                       // most tokens of a chat, stored ones and rows together, that it can do
    int round = 1;                              // `rows` is rounded up to a multiple of this, to save pipelines. The exact number stays in Check
    std::shared_ptr<std::atomic<uint64_t>> used;    // made by Register: the numbers of rows it was really encoded with, bit n for n rows, bit 0 for 64 and more
};
std::vector<Way> & ways();                      // in the order in which they are tried
struct Register { Register(Way w); };

template<class L, class P, class F> Way::Encode steps_for(F f) {
    return [f](Encoder & e, const Layer & l, const Places & p, int rows) { f(e, static_cast<const L &>(l), static_cast<const P &>(p), rows); };
}

// An order of a weight in memory: the same numbers at other places, made by the processor while loading. `file` are the weight's bytes as they
// are in the file. `back` makes the file's bytes again, for the test that nothing is lost; an order that
// rounds has none, and only ways with exact = false may use it. `fits` says no if this weight can't have the order.
struct Order {
    const char * name;
    std::function<size_t(const Tensor &)> bytes;
    std::function<void(const Chip &, const Tensor &, const uint8_t * file, uint8_t * to)> make, back;
    std::function<bool(const Tensor &, const uint8_t * file)> fits = nullptr;
};
std::vector<Order> & orders();

}  // namespace core
