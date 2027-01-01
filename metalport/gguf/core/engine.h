// The engine's own parts. Kernels need core.h and the model's header only.
#pragma once
#include "core.h"
#include <string_view>
#include <unordered_map>

namespace core {

[[noreturn]] void fail(const char * format, ...);
inline void need(bool ok, const char * what) { if (!ok) fail("%s", what); }

// Kernels: every .metal file of the folders is compiled on its own, with core.metal in front, so names only clash inside a file.
struct Engine {
    Chip chip;
    id<MTLCommandQueue> queue = nil;
    Span check;             // the Check of the pass that is being encoded
    int rows = 0;
    bool trace = false;     // every step alone in its own command buffer, with its time. Nothing overlaps then

    explicit Engine(const std::vector<std::string> & folders);
    bool has(const Way & way) const;
    id<MTLComputePipelineState> pipeline(std::string_view function);
    id<MTLBuffer> room(size_t bytes);               // shared memory, filled with 0
    void report();                                  // the trace's times by name

    std::vector<id<MTLLibrary>> libraries;
    std::unordered_map<std::string, size_t> where;  // function -> library
    std::unordered_map<std::string, id<MTLComputePipelineState>> made[65];      // by the number of rows
    std::map<std::string, std::pair<double, int>> times;
};

// A GGUF file: where each tensor lies, and its bytes read past the system's cache.
struct File {
    struct Place { std::string type; int64_t ne[3]; size_t at, bytes; };
    std::map<std::string, Place> tensors;
    std::map<std::string, double> numbers;          // the plain numbers among its keys

    explicit File(const std::string & path);
    ~File();
    void read(const Place & place, void * to) const;
    int direct = -1;
};
size_t row_bytes(const std::string & type, int64_t values);

}  // namespace core
